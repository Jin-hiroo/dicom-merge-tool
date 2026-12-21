"""検証用の合成 DICOM シリーズ (患者データなしでパイプラインを検証できる)。

正解オブジェクトを z 方向に 2 分割して撮影したことにし、B の ImagePositionPatient だけを
既知の offset ずらして書く (B を -offset 動かせば正解に戻る)。
"""
from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
from pydicom.dataset import Dataset, FileDataset, FileMetaDataset
from pydicom.uid import CTImageStorage, ExplicitVRLittleEndian, generate_uid

AIR, BONE, SOFT = -1000, 900, 40


def phantom_hu(x, y, z):
    """世界座標 (mm) から HU を返す。回転を検出できるよう非対称にしてある。"""
    out = np.full(x.shape, AIR, dtype=np.int16)
    r = np.sqrt(x ** 2 + y ** 2)
    in_z = (z >= 0.0) & (z <= 200.0)
    out[(r <= 40.0) & in_z] = SOFT                          # 体幹 (閉じた円柱)
    out[(r <= 40.0) & (r >= 32.0) & in_z] = BONE            # 骨の外殻
    # +x 側だけの稜線 (回転ズレを検出できる)
    out[(np.abs(y) <= 7.0) & (x > 12.0) & (x <= 28.0) & (z >= 20.0) & (z <= 180.0)] = BONE
    # 重複域の真ん中の球 (継ぎ目の検証用)
    out[((x - 6.0) ** 2 + (y + 14.0) ** 2 + (z - 100.0) ** 2) <= 10.0 ** 2] = BONE
    return out


def sample_volume(origin, spacing, dims):
    """(nz, ny, nx) の HU ボリュームを軸平行グリッド上でサンプルする。"""
    axes = [origin[i] + spacing[i] * np.arange(dims[i]) for i in (2, 1, 0)]
    zz, yy, xx = np.meshgrid(*axes, indexing="ij")
    return phantom_hu(xx, yy, zz)


def write_series(folder, volume, origin, spacing, description,
                 series_uid=None, study_uid=None, frame_uid=None):
    """(nz, ny, nx) のボリュームを CT DICOM シリーズとして書き出す。"""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    nz, ny, nx = volume.shape
    series_uid, study_uid, frame_uid = (u or generate_uid()
                                        for u in (series_uid, study_uid, frame_uid))
    for k in range(nz):
        meta = FileMetaDataset()
        meta.MediaStorageSOPClassUID = CTImageStorage
        meta.MediaStorageSOPInstanceUID = generate_uid()
        meta.TransferSyntaxUID = ExplicitVRLittleEndian
        meta.ImplementationClassUID = generate_uid()
        path = str(folder / f"slice_{k:04d}.dcm")
        ds = FileDataset(path, Dataset(), file_meta=meta, preamble=b"\0" * 128)
        z = float(origin[2] + k * spacing[2])
        for key, value in {
            "SOPClassUID": CTImageStorage, "SOPInstanceUID": meta.MediaStorageSOPInstanceUID,
            "Modality": "CT", "PatientName": "PHANTOM^TEST", "PatientID": "PHANTOM001",
            "StudyInstanceUID": study_uid, "SeriesInstanceUID": series_uid,
            "FrameOfReferenceUID": frame_uid, "SeriesDescription": description,
            "SeriesNumber": 1, "InstanceNumber": k + 1, "Rows": ny, "Columns": nx,
            # PixelSpacing = [行間隔(y), 列間隔(x)] の順
            "PixelSpacing": [float(spacing[1]), float(spacing[0])],
            "SliceThickness": float(spacing[2]), "SpacingBetweenSlices": float(spacing[2]),
            "ImageOrientationPatient": [1.0, 0.0, 0.0, 0.0, 1.0, 0.0],
            "ImagePositionPatient": [float(origin[0]), float(origin[1]), z],
            "SliceLocation": z, "SamplesPerPixel": 1, "PhotometricInterpretation": "MONOCHROME2",
            "BitsAllocated": 16, "BitsStored": 16, "HighBit": 15,
            "PixelRepresentation": 0,       # 符号なし + intercept (実機と同じ形)
            "RescaleIntercept": -1024.0, "RescaleSlope": 1.0,
        }.items():
            setattr(ds, key, value)
        ds.PixelData = np.clip(volume[k].astype(np.int32) + 1024, 0, 65535) \
            .astype(np.uint16).tobytes()
        ds.save_as(path, enforce_file_format=True)
    return series_uid


def build(root, offset=(7.0, -4.0, 11.0), spacing=(1.0, 1.0, 2.0), clean=True):
    """2 シリーズ (A: z=0..120mm、B: z=80..200mm、40mm 重複) を生成し、正解情報を返す。"""
    root = Path(root)
    if clean and root.exists():
        shutil.rmtree(root)
    root.mkdir(parents=True, exist_ok=True)
    n = 96
    x0 = -(n // 2) * spacing[0]
    nz = int(120 / spacing[2]) + 1
    vol_a = sample_volume((x0, x0, 0.0), spacing, (n, n, nz))
    write_series(root / "seriesA", vol_a, (x0, x0, 0.0), spacing, "PHANTOM A (lower)")
    vol_b = sample_volume((x0, x0, 80.0), spacing, (n, n, nz))
    recorded_b = tuple(float(v + d) for v, d in zip((x0, x0, 80.0), offset))
    write_series(root / "seriesB", vol_b, recorded_b, spacing, "PHANTOM B (upper)",
                 frame_uid=generate_uid())
    return {"root": root, "folder_a": root / "seriesA", "folder_b": root / "seriesB",
            "offset": tuple(float(v) for v in offset),
            "correction": tuple(float(-v) for v in offset), "overlap_mm": 40.0}


if __name__ == "__main__":
    import sys
    info = build(sys.argv[1] if len(sys.argv) > 1 else "tests/phantom_data")
    print("生成しました:", info["root"], " 正解の補正:", info["correction"])
