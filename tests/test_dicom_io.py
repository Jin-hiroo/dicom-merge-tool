"""DICOM 読込の検証: ジオメトリと HU が生成時の値と一致するか。"""
import shutil
import time

import numpy as np
import pydicom
import pytest

from app.core import dicom_io


def test_scan_finds_one_series_per_folder(phantom):
    a, b = (dicom_io.scan_folder(phantom[k]) for k in ("folder_a", "folder_b"))
    assert len(a) == 1 and len(b) == 1
    assert a[0].n_slices == 61 and b[0].n_slices == 61
    assert a[0].modality == "CT" and a[0].spacing_consistent


def test_geometry_and_hu(volumes, phantom):
    va, vb = volumes
    # PixelSpacing=[行(y), 列(x)] を x,y に取り違えていないこと
    assert np.allclose(va.spacing, (1.0, 1.0, 2.0))
    # Rescale が適用され HU になっていること (空気・骨・軟部組織)
    assert int(va.array.min()) == -1000 and int(va.array.max()) == 900
    assert np.any(va.array == 40)
    # B は仕込んだ offset ぶんずれて記録されている
    assert np.allclose(va.origin[2], 0.0)
    off = phantom["offset"]
    assert np.allclose(vb.origin, np.array(va.origin) + [off[0], off[1], 80.0 + off[2]])
    assert np.allclose(va.world_bounds()[1][2], 120.0)
    # 位置でソートされていること (中央スライスに骨がある)
    assert va.array[va.shape_zyx[0] // 2].max() == 900


@pytest.mark.parametrize("edit", [
    {}, {"PixelRepresentation": 1, "BitsStored": 12}, {"PixelRepresentation": None},
    {"BitsStored": None}, {"BitsStored": 17}, {"SamplesPerPixel": None},
    {"PhotometricInterpretation": None}, {"PhotometricInterpretation": "FOO"},
    {"NumberOfFrames": 0}, {"FloatPixelData": bytes(4)}, {"DoubleFloatPixelData": bytes(8)}])
def test_pixels_follow_pydicom(phantom, edit):
    """直接読みも pixel_array と同じ値、要素が欠けていれば同じ例外になること。"""
    ds = pydicom.dcmread(dicom_io.scan_folder(phantom["folder_a"])[0].files[30][1])
    for key, value in edit.items():
        delattr(ds, key) if value is None else setattr(ds, key, value)
    try:
        want = ds.pixel_array
    except Exception as exc:    # noqa: BLE001  例外の型をそろえる
        with pytest.raises(type(exc)):
            dicom_io._pixels(ds, ds.Rows, ds.Columns)
    else:
        assert np.array_equal(dicom_io._pixels(ds, ds.Rows, ds.Columns), want)


@pytest.mark.parametrize("cancel", [None, lambda: time.sleep(0.3) or True])
def test_failed_load_leaves_no_scratch(phantom, tmp_path, cancel):
    """多くのスライスが読めなくても、元の例外 (または中断) で終わり作業ファイルを残さない。"""
    shutil.copytree(phantom["folder_a"], tmp_path / "a")
    info = dicom_io.scan_folder(tmp_path / "a")[0]
    for _, f in info.files[20:]:
        f.unlink()
    if cancel:
        assert dicom_io.load_series(info, tmp_path / "s", cancel_cb=cancel) is None
    else:
        with pytest.raises(FileNotFoundError):
            dicom_io.load_series(info, tmp_path / "s")
    assert list((tmp_path / "s").iterdir()) == []
