"""メッシュ化・指標・STL 書出しの検証。"""
import time

import pytest
import vtk

from app.core import meshing, metrics
from app.core.export_stl import write_stl


def test_preview_surface(volumes, tmp_path):
    """プレビューは速く、ボリュームの内側に収まり、STL に書いて読み戻せること。"""
    va, _ = volumes
    t0 = time.time()
    poly, factor, small = meshing.preview_surface(va, 250)
    assert time.time() - t0 < 5.0, "プレビューが遅すぎる"
    assert poly.GetNumberOfPolys() > 0 and factor >= 1 and small.nbytes <= va.nbytes
    b, vb = poly.GetBounds(), va.world_bounds()
    assert b[0] >= vb[0][0] - 2 and b[1] <= vb[1][0] + 2
    assert b[4] >= vb[0][2] - 2 and b[5] <= vb[1][2] + 2

    stats = write_stl(poly, tmp_path / "out.stl")
    assert stats["file_bytes"] > 84
    reader = vtk.vtkSTLReader()
    reader.SetFileName(str(tmp_path / "out.stl"))
    reader.Update()
    assert reader.GetOutput().GetNumberOfPolys() == stats["triangles"]


@pytest.mark.parametrize("target, smooth, high_quality, limit", [
    (5000, 10, False, 7000), (3000, 10, False, 6000), (3000, 0, True, 6000)])
def test_export_surface_decimates_to_target(volumes, target, smooth, high_quality, limit):
    """間引きが効き (平滑化より先に行う)、目標付近に収まること。"""
    poly = meshing.export_surface(volumes[0], 250, target_triangles=target,
                                  smooth_iterations=smooth, high_quality=high_quality)
    assert 0 < poly.GetNumberOfPolys() <= limit


def test_metrics_peak_at_truth(volumes, truth):
    """★ 正解の変換で表面誤差が最小・Dice が最大になり、ズラすと悪化すること。"""
    (va, vb), good, off = volumes, truth, truth.copy()
    off[2, 3] += 8.0
    metric = metrics.SurfaceMetric(meshing.preview_surface(va, 250)[0],
                                   meshing.preview_surface(vb, 250)[0])
    assert metric.ready
    g, o, nothing = metric.evaluate(good), metric.evaluate(off), metric.evaluate(None)
    assert g["n_overlap"] > 0 and g["mean_mm"] < 2.0
    assert g["mean_mm"] < o["mean_mm"] and g["mean_mm"] < nothing["mean_mm"]

    dice_good = metrics.dice_score(va, vb, 250, good)["dice"]
    assert dice_good > 0.95 and dice_good > metrics.dice_score(va, vb, 250, off)["dice"]
