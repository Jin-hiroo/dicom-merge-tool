"""DICOM シリーズの検出と読み込み。

読み込みは 1 スライスずつ memmap に書き出すストリーミング方式。
全スライスを一度に RAM へ載せないため 500 スライス超でも安全。
"""
from __future__ import annotations

import logging
import traceback
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pydicom
from pydicom.errors import InvalidDicomError
from pydicom.uid import ExplicitVRLittleEndian, ImplicitVRLittleEndian

from app import config
from app.core.volume import Volume, new_memmap

log = logging.getLogger(__name__)

# 患者・検査の同一性を保つために DICOM 書き出しまで引き継ぐ項目 (SeriesInfo の属性名)
PATIENT_STUDY_FIELDS = ("patient_id", "patient_name", "patient_birth_date",
                        "patient_sex", "study_uid", "study_date", "study_time",
                        "study_id", "study_description", "accession_number")
# 文字列で持つヘッダ項目: SeriesInfo の属性名 -> DICOM キーワード
_TEXT_FIELDS = {
    "description": "SeriesDescription", "modality": "Modality",
    "patient_id": "PatientID", "patient_name": "PatientName",
    "patient_birth_date": "PatientBirthDate", "patient_sex": "PatientSex",
    "study_uid": "StudyInstanceUID", "study_date": "StudyDate",
    "study_time": "StudyTime", "study_id": "StudyID",
    "study_description": "StudyDescription", "accession_number": "AccessionNumber",
    "frame_of_reference": "FrameOfReferenceUID",
}
# スライス読み込みのスレッド数。ファイル I/O と numpy の間は GIL が外れる
_READ_THREADS = 4


@dataclass
class SeriesInfo:
    """ピクセルを読まずにヘッダだけで作るシリーズの要約。"""
    uid: str
    folder: Path
    files: list = field(default_factory=list)       # (sort_key, path) をソート済みで保持
    description: str = ""
    modality: str = ""
    patient_id: str = ""
    patient_name: str = ""
    patient_birth_date: str = ""
    patient_sex: str = ""
    study_uid: str = ""
    study_date: str = ""
    study_time: str = ""
    study_id: str = ""
    study_description: str = ""
    accession_number: str = ""
    rows: int = 0
    cols: int = 0
    pixel_spacing: tuple = (1.0, 1.0)               # (行間隔, 列間隔) = (y, x)
    slice_spacing: float = 1.0
    spacing_consistent: bool = True
    spacing_warning: str = ""
    row_cosine: tuple = (1.0, 0.0, 0.0)
    col_cosine: tuple = (0.0, 1.0, 0.0)
    origin: tuple = (0.0, 0.0, 0.0)
    frame_of_reference: str = ""

    @property
    def n_slices(self) -> int:
        return len(self.files)

    @property
    def shape_zyx(self) -> tuple:
        return (self.n_slices, self.rows, self.cols)

    @property
    def nbytes(self) -> int:
        return self.n_slices * self.rows * self.cols * 2

    def label(self) -> str:
        desc = self.description or "(無題)"
        return f"{desc} — {self.n_slices} スライス / {self.cols}x{self.rows}"


def _as_floats(value, default):
    try:
        return tuple(float(v) for v in value)
    except (TypeError, ValueError):
        return default


def scan_folder(folder, progress_cb=None, cancel_cb=None) -> list[SeriesInfo]:
    """フォルダを再帰走査し SeriesInstanceUID ごとにシリーズを構築する。

    ピクセルデータは読まない (stop_before_pixels=True) ので高速。
    """
    folder = Path(folder)
    paths = [p for p in folder.rglob("*") if p.is_file() and not p.name.startswith(".")]
    total = max(len(paths), 1)
    groups: dict[str, list] = {}

    for idx, path in enumerate(paths):
        if cancel_cb and cancel_cb():
            return []
        if progress_cb and idx % 25 == 0:
            progress_cb(int(idx / total * 100), f"DICOM を走査中… {idx}/{total}")
        try:
            ds = pydicom.dcmread(str(path), stop_before_pixels=True, force=False)
        except (InvalidDicomError, OSError, AttributeError):
            continue
        uid = getattr(ds, "SeriesInstanceUID", None)
        if uid is None or not hasattr(ds, "PixelSpacing"):
            continue
        groups.setdefault(uid, []).append((path, ds))

    series = [s for uid, items in groups.items()
              if (s := _build_series(uid, folder, items)) is not None]
    series.sort(key=lambda s: (-s.n_slices, s.description))
    if progress_cb:
        progress_cb(100, f"{len(series)} 件のシリーズを検出しました")
    return series


def _build_series(uid, folder, items) -> SeriesInfo | None:
    ref = items[0][1]
    iop = _as_floats(getattr(ref, "ImageOrientationPatient", None),
                     (1.0, 0.0, 0.0, 0.0, 1.0, 0.0))
    row_cos = np.array(iop[:3], float)
    col_cos = np.array(iop[3:], float)
    n = np.cross(row_cos, col_cos)
    norm = np.linalg.norm(n)
    if norm < 1e-9:
        log.warning("シリーズ %s: ImageOrientationPatient が不正", uid)
        return None
    n /= norm

    # 法線方向への射影でソートする (InstanceNumber は信用しない)
    keyed = []
    for path, ds in items:
        ipp = np.array(_as_floats(getattr(ds, "ImagePositionPatient", None),
                                  (0.0, 0.0, 0.0)), float)
        keyed.append((float(np.dot(ipp, n)), path, ipp))
    keyed.sort(key=lambda t: t[0])

    spacing_z, consistent, warn = _slice_spacing(
        np.array([k[0] for k in keyed], float), ref)
    ps = _as_floats(getattr(ref, "PixelSpacing", None), (1.0, 1.0))

    return SeriesInfo(
        uid=uid,
        folder=Path(folder),
        files=[(k[0], k[1]) for k in keyed],
        rows=int(getattr(ref, "Rows", 0)),
        cols=int(getattr(ref, "Columns", 0)),
        pixel_spacing=(float(ps[0]), float(ps[1])),
        slice_spacing=spacing_z,
        spacing_consistent=consistent,
        spacing_warning=warn,
        row_cosine=tuple(row_cos),
        col_cosine=tuple(col_cos),
        origin=tuple(keyed[0][2]),
        **{k: str(getattr(ref, kw, "") or "") for k, kw in _TEXT_FIELDS.items()},
    )


def _slice_spacing(projections: np.ndarray, ref) -> tuple[float, bool, str]:
    """スライス間隔とその一貫性を判定する。"""
    if len(projections) < 2:
        return float(getattr(ref, "SliceThickness", 1.0) or 1.0), True, ""
    diffs = np.diff(projections)
    median = float(np.median(diffs))
    if abs(median) < 1e-9:
        return 1.0, False, "スライス位置が重複しています"
    spread = float(np.max(np.abs(diffs - median)))
    if spread > max(0.01 * abs(median), 1e-3):
        warn = (f"スライス間隔が不均等です (中央値 {median:.3f} mm, "
                f"最大ずれ {spread:.3f} mm)。等間隔として読み込みます。")
        return abs(median), False, warn
    return abs(median), True, ""


# ----------------------------------------------------------------------
def load_series(info: SeriesInfo, scratch_dir=None,
                progress_cb=None, cancel_cb=None) -> Volume | None:
    """シリーズを HU の int16 memmap として読み込み Volume を返す。

    キャンセルされた場合は None を返す。
    """
    nz, ny, nx = info.shape_zyx
    if nz == 0 or ny == 0 or nx == 0:
        raise ValueError("シリーズにスライスがありません")

    arr, path = new_memmap((nz, ny, nx), scratch_dir, prefix="series")

    def read(k, fpath):
        _read_hu_slice(fpath, ny, nx, arr[k])

    cancelled = False
    try:
        # 読み込みはスレッドに任せ、進捗とキャンセルはこのスレッドで順に見る
        with ThreadPoolExecutor(_READ_THREADS) as pool:
            jobs = [pool.submit(read, k, f) for k, (_, f) in enumerate(info.files)]
            try:
                for k, job in enumerate(jobs):
                    cancelled = bool(cancel_cb and cancel_cb())
                    if cancelled:
                        break
                    if progress_cb and (k % 5 == 0 or k == nz - 1):
                        progress_cb(int((k + 1) / nz * 100),
                                    f"{info.description or 'シリーズ'} を読込中… {k + 1}/{nz}")
                    job.result()
            finally:
                for job in jobs:        # 中断・失敗時は残りを読まない
                    job.cancel()
        if cancelled:
            del arr
            Path(path).unlink(missing_ok=True)
            return None
        arr.flush()
    except Exception as exc:
        # 読み込みスレッドのフレームが memmap を握ったままだと消せない (Windows)
        traceback.clear_frames(exc.__traceback__)
        del arr
        Path(path).unlink(missing_ok=True)
        raise

    direction = np.stack([np.array(info.row_cosine, float),
                          np.array(info.col_cosine, float),
                          np.cross(info.row_cosine, info.col_cosine)], axis=1)
    # PixelSpacing = [行間隔(y), 列間隔(x)] の順である点に注意
    spacing = (float(info.pixel_spacing[1]),
               float(info.pixel_spacing[0]),
               float(info.slice_spacing))
    meta = {"series_uid": info.uid, "modality": info.modality,
            "frame_of_reference": info.frame_of_reference, "n_slices": nz,
            "spacing_warning": info.spacing_warning}
    meta.update((k, getattr(info, k)) for k in PATIENT_STUDY_FIELDS)
    return Volume(array=arr, spacing=spacing,
                  origin=tuple(float(v) for v in info.origin),
                  direction=direction,
                  name=info.description or f"Series {info.uid[-8:]}",
                  meta=meta, path=Path(path))


def _pixels(ds, ny: int, nx: int) -> np.ndarray:
    """ds.pixel_array と同じ値。非圧縮 16bit 1 フレームはバッファを直接読む (速い)。"""
    ts = getattr(getattr(ds, "file_meta", None), "TransferSyntaxUID", None)
    if (ts in (ExplicitVRLittleEndian, ImplicitVRLittleEndian) and "PixelData" in ds
            and ds.get("SamplesPerPixel", 1) == 1 and ds.get("BitsAllocated") == 16
            and int(ds.get("NumberOfFrames") or 1) == 1
            and (ds.get("Rows"), ds.get("Columns")) == (ny, nx)
            and len(ds.PixelData) == ny * nx * 2):
        px = np.frombuffer(ds.PixelData, "<i2" if ds.get("PixelRepresentation") else "<u2")
        shift = 16 - int(ds.get("BitsStored") or 16)
        if shift:   # pydicom と同じく、使っていない上位ビットを捨てる (符号付きは符号拡張)
            px = np.right_shift(np.left_shift(px, shift), shift)
        return px.reshape(ny, nx)
    return ds.pixel_array


def _read_hu_slice(path, ny, nx, out: np.ndarray) -> None:
    """1 スライスを読み、HU (int16) にして out へ書く。"""
    ds = pydicom.dcmread(str(path))
    px = _pixels(ds, ny, nx)
    if px.shape != (ny, nx):
        raise ValueError(f"{Path(path).name}: スライス寸法が不一致 "
                         f"({px.shape} != {(ny, nx)})")
    slope = float(getattr(ds, "RescaleSlope", 1.0) or 1.0)
    intercept = float(getattr(ds, "RescaleIntercept", 0.0) or 0.0)
    if (slope == 1.0 and intercept.is_integer() and abs(intercept) <= 1 << 16
            and px.dtype.kind in "iu" and px.dtype.itemsize <= 2):
        # 16bit 整数 + 整数 intercept は float32 でも誤差なく表せるので、
        # 整数のまま計算しても float32 経由と同じ値になる (そして速い)
        c = int(intercept)
        if px.dtype.itemsize == 2 and out.dtype == np.int16:
            info = np.iinfo(px.dtype)
            lo = max(config.HU_MIN - c, info.min)
            hi = min(config.HU_MAX - c, info.max)
            if lo <= hi:
                # 先に格納値で切れば足した結果は int16 に収まるので、
                # 16bit の折り返し加算でそのまま正しい値になる
                np.add(np.clip(px, lo, hi).view(np.uint16), np.uint16(c & 0xFFFF),
                       out=out.view(np.uint16))
                return
        hu = px.astype(np.int32)
        hu += c
    else:
        hu = px.astype(np.float32) * slope + intercept
    out[...] = np.clip(hu, config.HU_MIN, config.HU_MAX, out=hu)
