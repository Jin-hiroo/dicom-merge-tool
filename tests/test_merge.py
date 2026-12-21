"""リサンプル・ブレンド・融合の検証 (正解の変換なら解析的な正解オブジェクトと一致する)。"""
import numpy as np
import pytest

from app.core import blend, resample
from tests.make_phantom import sample_volume


def bone_dice(merged):
    truth = sample_volume(merged.origin, merged.spacing, merged.shape_xyz)
    m, t = merged.array >= 250, truth >= 250
    return 2 * np.count_nonzero(m & t) / (np.count_nonzero(m) + np.count_nonzero(t)), truth


def test_output_grid_and_seam(volumes, phantom, truth):
    va, vb = volumes
    grid = resample.compute_output_grid(va, vb, truth)
    assert np.isclose(grid["bounds"][0][2], 0.0)       # 正解オブジェクトの z 範囲全体
    assert np.isclose(grid["bounds"][1][2], 200.0)
    assert not grid["adjusted"]                         # ファントムは予算内に収まる
    assert np.allclose(grid["spacing"], np.minimum(va.spacing, vb.spacing))
    axis, lo, hi, a_first = blend.seam_axis(grid["fixed_bounds"], grid["moving_bounds"])
    assert axis == 2 and a_first                        # 継ぎ目は z、A が低い側
    assert np.isclose(hi - lo, phantom["overlap_mm"])


@pytest.mark.parametrize("mode, dz", [(blend.MODE_FEATHER, 0.0), (blend.MODE_MAX, 0.0),
                                      (blend.MODE_MEAN, 0.0), (blend.MODE_FEATHER, 6.0)])
def test_merge_matches_ground_truth_only_when_aligned(volumes, truth, scratch, mode, dz):
    t = truth.copy()
    t[2, 3] += dz
    merged, _ = resample.merge_volumes(*volumes, t, mode=mode, scratch_dir=scratch)
    dice, truth = bone_dice(merged)
    if dz:      # ズラせば一致度が下がること (指標が意味を持つ)
        assert dice < 0.99
        return
    assert np.abs(merged.array.astype(np.float32) - truth).mean() < 1.0
    assert dice > 0.99
    # 片方にしか無い領域 (A だけの z=40、B だけの z=160) の骨がそのまま残ること
    for z in (40.0, 160.0):
        assert merged.array[int((z - merged.origin[2]) / merged.spacing[2])].max() >= 250


def test_cancel_returns_none(volumes, truth, scratch):
    assert resample.merge_volumes(*volumes, truth, scratch_dir=scratch,
                                  cancel_cb=lambda: True)[0] is None


def test_blend_slab_and_feather():
    a = np.array([[[100, 200]]], dtype=np.int16)
    b = np.array([[[300, 0]]], dtype=np.int16)
    both = np.ones((1, 1, 2), dtype=bool)
    assert blend.blend_slab(a, both, b, both, blend.MODE_MAX).tolist() == [[[300, 200]]]
    assert blend.blend_slab(a, both, b, both, blend.MODE_MEAN).tolist() == [[[200, 100]]]
    # 片方だけ有効な領域は、その値がそのまま出る
    out = blend.blend_slab(a, np.array([[[True, False]]]), b, np.array([[[False, True]]]),
                           blend.MODE_MAX)
    assert out.tolist() == [[[100, 0]]]
    x = np.array([0.0, 5.0, 10.0])
    assert np.allclose(blend.feather_weights(x, 0.0, 10.0, a_first=True), [0.0, 0.5, 1.0])
    assert np.allclose(blend.feather_weights(x, 0.0, 10.0, a_first=False), [1.0, 0.5, 0.0])
