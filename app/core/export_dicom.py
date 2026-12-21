"""CT DICOM シリーズとしての書き出し (``dicom_io.py`` で読み戻すと同じジオメトリと HU)。

派生データなので ImageType は DERIVED/SECONDARY。患者・検査情報は元シリーズから引き継ぎ、
SeriesInstanceUID と FrameOfReferenceUID は新規に採番する。
"""
from __future__ import annotations

import datetime
import os
import re
import struct
import uuid
from collections import deque
from contextlib import suppress
from concurrent.futures import ThreadPoolExecutor, wait
from pathlib import Path

import numpy as np
from pydicom.dataset import Dataset, FileMetaDataset, validate_file_meta
from pydicom.filebase import DicomBytesIO
from pydicom.filewriter import write_data_element
from pydicom.uid import CTImageStorage, ExplicitVRLittleEndian, generate_uid

from app import config
from app.core.volume import Volume

# 実機 CT と同じ 16bit 符号なし + intercept で格納する (符号付きより対応ビューアが多い)
STORED_INTERCEPT, STORED_SLOPE, STORED_MAX = -1024.0, 1.0, 65535
DEFAULT_WINDOW_CENTER, DEFAULT_WINDOW_WIDTH = 500, 2000    # 骨を見る既定の表示ウィンドウ
DERIVED_SERIES_NUMBER_BASE = 9000  # 元検査のシリーズ番号と衝突しないよう高い番号から
CHARSET = "ISO_IR 192"      # UTF-8 (説明に日本語が来ても壊れない)
# スライスごとに変わる要素 (SOPInstanceUID, InstanceNumber, ImagePositionPatient, SliceLocation)
_PER_SLICE = (0x00080018, 0x00200013, 0x00200032, 0x00201041)
# File Meta で変わる要素: MediaStorageSOPInstanceUID, ImplementationClassUID
_PER_SLICE_META = (0x00020003, 0x00020012)
_WRITERS = min(4, os.cpu_count() or 1)


def sanitize_name(text: str, fallback: str = "MERGED") -> str:
    """フォルダ名に使える ASCII 文字列にする (英数字が 3 文字未満なら fallback)。"""
    ascii_only = re.sub(r"[^A-Za-z0-9._-]+", "_", str(text)).strip("_")
    return fallback if len(re.sub(r"[^A-Za-z0-9]", "", ascii_only)) < 3 else ascii_only


def _sources(volume: Volume):
    return volume.meta.get("source_names") or volume.meta.get("merged_from")


def dicom_folder_name(volume: Volume) -> str:
    """書き出し先フォルダ名。日付を入れて取り違えを防ぐ。"""
    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M")
    if _sources(volume):
        return f"MERGED_CT_{len(_sources(volume))}series_{stamp}"
    return f"{sanitize_name(volume.name, 'CT')}_{stamp}"


def unique_dir(parent, name: str) -> Path:
    """<parent>/<name> を作る。既にあれば連番を付ける。"""
    candidate, n = Path(parent) / name, 2
    while candidate.exists():
        candidate, n = Path(parent) / f"{name}_{n}", n + 1
    candidate.mkdir(parents=True)
    return candidate


def _derivation_text(volume: Volume) -> str:
    """由来を ASCII で 1 行にまとめる (DerivationDescription は短い方が安全)。"""
    parts = [f"{config.APP_NAME.split()[0]} merged volume"]
    if _sources(volume):
        parts.append("from " + ", ".join(sanitize_name(s) for s in _sources(volume)))
    if volume.meta.get("blend_mode"):
        parts.append(f"blend={volume.meta['blend_mode']}")
    if volume.meta.get("overlap_mm"):
        parts.append(f"overlap={float(volume.meta['overlap_mm']):.1f}mm")
    return "; ".join(parts)[:1024]


def plan_export(volume: Volume, out_dir, series_description: str | None = None) -> dict:
    """書き出し前に見積もりを返す (UI の確認ダイアログ用)。"""
    nz, ny, nx = volume.shape_zyx
    return {"slices": nz, "rows": ny, "columns": nx, "bytes_per_slice": ny * nx * 2,
            "total_bytes": ny * nx * 2 * nz + nz * 2048,   # ヘッダぶんを概算で加算
            "folder": str(out_dir),
            "series_description": series_description or default_description(volume)}


def default_description(volume: Volume) -> str:
    """既定のシリーズ説明。互換性優先で ASCII にしておく。"""
    n = len(volume.meta.get("source_names") or []) or 2
    if volume.meta.get("merged_from"):
        return f"MERGED CT ({n} series) - head3Dv1"
    return f"{sanitize_name(volume.name, 'CT')} - head3Dv1"


def export_volume_to_dicom(volume: Volume, out_dir, series_description: str | None = None,
                           threshold: float | None = None, series_number: int | None = None,
                           progress_cb=None, cancel_cb=None) -> dict | None:
    """CT DICOM シリーズとして書き出し、要約を返す (キャンセル時は書きかけを消して None)。

    threshold を指定すると、この HU 未満のボクセルを空気 (-1024 HU) にする。
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    nz, ny, nx = volume.shape_zyx
    if nz == 0 or ny == 0 or nx == 0:
        raise ValueError("空のボリュームは書き出せません")

    meta = volume.meta or {}
    now = datetime.datetime.now()
    date_str, time_str = now.strftime("%Y%m%d"), now.strftime("%H%M%S")
    series_uid, frame_uid = generate_uid(), generate_uid()
    # 同じ検査にぶら下げたいので StudyInstanceUID は引き継ぐ
    study_uid = meta.get("study_uid") or generate_uid()
    description = series_description or default_description(volume)
    direction = np.asarray(volume.direction, float)
    normal = direction[:, 2]
    origin = np.asarray(volume.origin, float)
    sx, sy, sz = (float(v) for v in volume.spacing)

    ds = Dataset()
    for key, value in {
        "SpecificCharacterSet": CHARSET,
        # 患者 (元シリーズから引き継ぐ)
        "PatientName": meta.get("patient_name") or "ANONYMOUS",
        "PatientID": meta.get("patient_id") or "UNKNOWN",
        "PatientBirthDate": meta.get("patient_birth_date") or "",
        "PatientSex": meta.get("patient_sex") or "",
        # 検査 (同じ検査にぶら下げる)
        "StudyInstanceUID": study_uid,
        "StudyDate": meta.get("study_date") or date_str,
        "StudyTime": meta.get("study_time") or time_str,
        "StudyID": meta.get("study_id") or "1",
        "StudyDescription": meta.get("study_description") or "",
        "AccessionNumber": meta.get("accession_number") or "",
        # シリーズ (新規採番)
        "Modality": "CT", "SeriesInstanceUID": series_uid,
        "SeriesNumber": int(series_number or DERIVED_SERIES_NUMBER_BASE + 1),
        "SeriesDescription": description, "FrameOfReferenceUID": frame_uid,
        "PositionReferenceIndicator": "",
        # 画像 (元データそのものではないので DERIVED)
        "SOPClassUID": CTImageStorage, "ImageType": ["DERIVED", "SECONDARY", "AXIAL"],
        "DerivationDescription": _derivation_text(volume),
        "ContentDate": date_str, "ContentTime": time_str,
        "AcquisitionNumber": 1, "ImagesInAcquisition": int(nz),
        # [行方向余弦 (i 軸), 列方向余弦 (j 軸)]
        "ImageOrientationPatient": [float(v) for v in direction[:, 0]]
        + [float(v) for v in direction[:, 1]],
        "PixelSpacing": [sy, sx],           # [行間隔(y), 列間隔(x)] の順
        "SliceThickness": sz, "SpacingBetweenSlices": sz,
        "Rows": int(ny), "Columns": int(nx), "SamplesPerPixel": 1,
        "PhotometricInterpretation": "MONOCHROME2",
        "BitsAllocated": 16, "BitsStored": 16, "HighBit": 15,
        "PixelRepresentation": 0,           # 符号なし + intercept
        "RescaleIntercept": STORED_INTERCEPT, "RescaleSlope": STORED_SLOPE,
        "RescaleType": "HU",
        "WindowCenter": DEFAULT_WINDOW_CENTER, "WindowWidth": DEFAULT_WINDOW_WIDTH,
        # スライスごとに入れ直す
        "SOPInstanceUID": None, "InstanceNumber": None, "SliceLocation": None,
        "ImagePositionPatient": None,
    }.items():
        setattr(ds, key, value)
    fm = FileMetaDataset()
    fm.MediaStorageSOPClassUID = CTImageStorage
    fm.MediaStorageSOPInstanceUID = fm.ImplementationClassUID = "1"   # 仮の値
    fm.TransferSyntaxUID = ExplicitVRLittleEndian
    validate_file_meta(fm, enforce_standard=True)

    # 全スライス共通の要素は 1 回だけ符号化し、スライスごとに変わる要素だけ
    # 符号化し直してタグ順につなぐ (save_as で丸ごと書くのと同じバイト列)。
    # PixelData (OW) はタグ順で最後なので、見出しだけ作って画素を後ろに書く。
    meta_parts = _template(fm, _PER_SLICE_META)
    parts = _template(ds, _PER_SLICE)
    parts[-1] += struct.pack("<HH2sHI", 0x7FE0, 0x0010, b"OW", 0, ny * nx * 2)

    # 画素の変換とファイル書き込みは GIL を手放すのでスレッドに回す
    run_id = uuid.uuid4().hex
    paths: dict[Path, Path] = {}  # 出力先 -> 一時ファイル (スライス順)
    created: set = set()
    pending: deque = deque()
    with ThreadPoolExecutor(_WRITERS) as pool:
        try:
            for k in range(nz):
                if cancel_cb and cancel_cb():
                    _abandon(pending, created)
                    return None
                if progress_cb and (k % 5 == 0 or k == nz - 1):
                    progress_cb(int((k + 1) / nz * 100),
                                f"DICOM を書き出し中… {k + 1}/{nz}")
                position = origin + normal * (k * sz)
                ds.SOPInstanceUID = fm.MediaStorageSOPInstanceUID = generate_uid()
                fm.ImplementationClassUID = generate_uid()
                ds.InstanceNumber = k + 1
                ds.ImagePositionPatient = [float(v) for v in position]
                ds.SliceLocation = float(np.dot(position, normal))
                fmeta = _fill(meta_parts, fm)
                # プリアンブル + "DICM" + グループ長 (UL) + File Meta + 本体
                head = (b"\0" * 128 + b"DICM" + struct.pack(
                    "<HH2sHI", 0x0002, 0x0000, b"UL", 4, len(fmeta))
                    + fmeta + _fill(parts, ds))
                temp = out_dir / f".{run_id}.{k}.tmp"
                paths[out_dir / f"IM{k + 1:05d}.dcm"] = temp
                pending.append(pool.submit(_write_slice, temp, head,
                                           volume.array[k], threshold, created))
                while len(pending) > 2 * _WRITERS:
                    pending.popleft().result()
            while True:
                # 書き終わるまで (成功を返す前も) 中断を見る。中断なら取り消して None を返す
                if cancel_cb and cancel_cb():
                    _abandon(pending, created)
                    return None
                if not pending:
                    break
                pending.popleft().result()
            # 全スライスが揃ってから順に置き換える。中断・失敗なら置き換えた分を戻す。
            if not _publish(paths, created, out_dir, run_id, cancel_cb):
                _abandon(pending, created)
                return None
        except BaseException:
            _abandon(pending, created)
            raise

    if progress_cb:
        progress_cb(100, "DICOM の書き出しが完了しました")
    return {"folder": str(out_dir), "files": len(paths), "slices": nz,
            "series_uid": series_uid, "study_uid": study_uid,
            "frame_of_reference": frame_uid, "series_description": description,
            "total_bytes": sum(p.stat().st_size for p in paths), "spacing": (sx, sy, sz),
            "shape_xyz": volume.shape_xyz, "thresholded": threshold is not None}


def _encode(elem) -> bytes:
    fp = DicomBytesIO()
    fp.is_little_endian, fp.is_implicit_VR = True, False
    write_data_element(fp, elem, CHARSET)
    return fp.getvalue()


def _template(ds, varying) -> list:
    """共通の要素は符号化済みのバイト列に、変わる要素はタグのまま並べる。"""
    parts, run = [], b""
    for elem in ds:
        if elem.tag in varying:
            parts += [run, elem.tag]
            run = b""
        else:
            run += _encode(elem)
    return parts + [run]


def _fill(parts, ds) -> bytes:
    return b"".join(p if isinstance(p, bytes) else _encode(ds[p]) for p in parts)


def _write_slice(path: Path, head: bytes, hu_slice, threshold, created: set) -> None:
    # 連続でないボリューム (転置など) も tobytes() と同じ C 順で書く
    pixels = np.ascontiguousarray(_stored_pixels(hu_slice, threshold))
    with open(path, "xb") as f:
        created.add(path)
        f.write(head)
        f.write(pixels)


def _stored_pixels(hu_slice, threshold) -> np.ndarray:
    """HU を格納値 (uint16, HU - intercept を 0..65535 に丸めたもの) にする。"""
    hu = np.asarray(hu_slice)
    if hu.dtype != np.int16:
        hu = hu.astype(np.int32)
    if threshold is not None:
        hu = np.where(hu >= int(threshold), hu, int(config.AIR_HU))
    if hu.dtype == np.int16:
        # int16 なら上限は越えない。下限で切ってから 16bit の折り返しで足す
        out = np.maximum(hu, int(STORED_INTERCEPT)).view(np.uint16)
        out += np.uint16(-int(STORED_INTERCEPT))
        return out
    return np.clip(hu - int(STORED_INTERCEPT), 0, STORED_MAX).astype(np.uint16)


def _publish(paths: dict, created: set, out_dir: Path, run_id: str, cancel_cb) -> bool:
    """一時ファイルを出力先へ順に移す。中断なら False、失敗なら例外。
    どちらの場合も (割り込みでも)、この実行で置いたファイルを消し、元からあったファイルを戻す。"""
    done = []  # (出力先, 一時ファイル, 退避先 or None)。名前を変える前に積む
    ok = False
    try:
        for k, (path, temp) in enumerate(paths.items()):
            if cancel_cb and cancel_cb():
                return False
            backup = out_dir / f".{run_id}.{k}.bak" if path.is_file() else None
            done.append((path, temp, backup))
            if backup is not None:
                os.replace(path, backup)
            os.replace(temp, path)
            created.discard(temp)
        ok = True
    finally:
        if not ok:
            _restore(done)
    for _, _, backup in done:
        if backup is not None:
            with suppress(OSError):
                backup.unlink()
    return True


def _restore(done) -> None:
    """ファイルの実際の状態を見て戻す。戻せなかったものがあれば例外で知らせる。
    割り込み (Ctrl-C) も全部戻し終えてから伝える。"""
    errors = []
    for path, temp, backup in reversed(done):
        try:
            if backup is not None and backup.exists():
                os.replace(backup, path)        # 置いた分があればそれごと元に戻す
            elif not temp.exists():
                path.unlink(missing_ok=True)    # 一時ファイルが移った = この実行が置いた
        except BaseException as e:
            errors.append(e)
    if errors:
        raise next((e for e in errors if not isinstance(e, OSError)), errors[0])


def _abandon(pending, paths) -> None:
    """書きかけを止め、書き終わるのを待ってから paths を消す。"""
    for f in pending:
        f.cancel()
    wait(pending)
    pending.clear()
    for p in paths:
        with suppress(OSError):
            p.unlink(missing_ok=True)


def read_back_volume(folder, scratch_dir=None):
    """書き出した DICOM を読み戻す (検証用の薄いヘルパ)。"""
    from app.core import dicom_io
    series = dicom_io.scan_folder(folder)
    if not series:
        raise ValueError(f"{folder} から CT シリーズを検出できませんでした")
    return dicom_io.load_series(series[0], scratch_dir)
