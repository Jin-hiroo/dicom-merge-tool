"""メモリ予算ガードの検証 (制約2)。"""
import numpy as np
import pytest

from app import config
from app.core import memory
from app.core.volume import Volume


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


@pytest.mark.parametrize("shape, f, fill", [
    ((7, 9, 11), 2, None), ((10, 12, 9), 3, None), ((16, 16, 16), 8, None),
    ((20, 19, 18), 9, None), ((5, 40, 40), 16, None), ((128,) * 3, 128, None),
    ((128,) * 3, 128, 2000), ((10, 20, 5), 10, None), ((10, 5, 20), 10, None),
    ((4, 8, 2), 4, None), ((4, 2, 8), 4, None)])
def test_downsample_matches_float_mean(shape, f, fill):
    """元の float32 平均 (z ごと) と同じ値で、大きな factor でも桁あふれしないこと。"""
    a = (np.full(shape, fill, np.int16) if fill is not None else
         np.random.default_rng(f).integers(-32768, 32768, shape, dtype=np.int16))
    cz, cy, cx = (max(n // f, 1) for n in shape)
    vol = Volume(a, (1.0,) * 3, (0.0,) * 3, np.eye(3))
    want = np.empty((cz, cy, cx), np.int16)
    for z in range(cz):
        sl = a[z * f:(z + 1) * f, :cy * f, :cx * f].astype(np.float32)
        try:
            blocks = sl.reshape(sl.shape[0], cy, f, cx, f)
        except ValueError:
            with pytest.raises(ValueError):
                vol.downsample(f)
            return
        want[z] = np.clip(blocks.mean(axis=(0, 2, 4)), config.HU_MIN, config.HU_MAX)
    got = vol.downsample(f).array
    assert got.dtype == np.int16 and np.array_equal(got, want)
