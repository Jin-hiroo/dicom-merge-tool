"""DICOM 読込の検証: ジオメトリと HU が生成時の値と一致するか。"""
import numpy as np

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
