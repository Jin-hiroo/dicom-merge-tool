"""メモリ予算ガードの検証 (制約2)。"""
import numpy as np

from app.core import memory


def test_sizes_and_binning():
    assert memory.volume_bytes((10, 20, 30), 2) == 12000
    assert memory.human(1024) == "1.0 KB"
    assert memory.human(1024**3) == "1.0 GB"
    # 512x512x600 の int16 (約 300MB) を 64MB に収める。予算内なら 1 のまま
    assert memory.binning_for_budget((600, 512, 512), 2, 64 * 1024**2) >= 2
    assert memory.binning_for_budget((10, 10, 10), 2, 64 * 1024**2) == 1


def test_fit_spacing_to_budget():
    """小さいグリッドはそのまま、予算超過ならスワップさせず自動的に粗くすること。"""
    small = np.array([[0.0, 0.0, 0.0], [100.0, 100.0, 100.0]])
    _, dims, adjusted, scale = memory.fit_spacing_to_budget(
        small, (1.0, 1.0, 1.0), budget_bytes=2 * 1024**3)
    assert (dims, adjusted, scale) == ((101, 101, 101), False, 1.0)

    big = np.array([[0.0, 0.0, 0.0], [500.0, 500.0, 2000.0]])
    spacing, dims, adjusted, scale = memory.fit_spacing_to_budget(
        big, (0.2, 0.2, 0.2), budget_bytes=256 * 1024**2)
    assert adjusted and scale > 1.0 and all(s > 0.2 for s in spacing)
    assert memory.volume_bytes(dims[::-1], 2) * 1.6 <= 256 * 1024**2


def test_preview_binning_keeps_volume_small(volumes):
    va, _ = volumes
    small = va.downsample(va.preview_binning(target_bytes=64 * 1024))
    assert small.nbytes <= va.nbytes
    # ダウンサンプル後もワールド範囲がほぼ保たれること
    assert np.allclose(small.world_bounds(), va.world_bounds(), atol=max(small.spacing))
