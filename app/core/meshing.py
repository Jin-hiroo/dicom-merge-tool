"""ボリューム → サーフェスメッシュ (vtkFlyingEdges3D)。プレビューは必ず三角形数を抑える。"""
from __future__ import annotations

import os

import vtk

from app import config
from app.core.volume import Volume

# VTK の SMP は既定で逐次実行。FlyingEdges・平滑化・法線を全コアで回す
# (出力は逐次と同じ。進捗コールバックは呼び出し元スレッドから来る)
if "VTK_SMP_BACKEND_IN_USE" not in os.environ:
    vtk.vtkSMPTools.SetBackend("STDThread")


def attach_progress(vtk_filter, progress_cb, cancel_cb, label: str, lo: int = 0, hi: int = 100):
    """VTK フィルタの進捗を Qt 側へ橋渡しし、キャンセル時に中断させる。"""
    if progress_cb is None and cancel_cb is None:
        return

    def _observer(caller, _event):
        if cancel_cb and cancel_cb():
            caller.SetAbortExecute(1)
            return
        if progress_cb:
            progress_cb(int(lo + (hi - lo) * float(caller.GetProgress())), label)

    vtk_filter.AddObserver(vtk.vtkCommand.ProgressEvent, _observer)


def extract_surface(image, threshold: float, target_triangles: int | None = None,
                    smooth_iterations: int = 0, fill_holes: bool = False,
                    fast_decimate: bool = False, progress_cb=None, cancel_cb=None):
    """vtkImageData から等値面を作る。fast_decimate=True は vtkDecimatePro (5 倍ほど速い)。"""
    def run(f, data, label, lo, hi):
        f.SetInputData(data)
        attach_progress(f, progress_cb, cancel_cb, label, lo, hi)
        f.Update()
        return f.GetOutput()

    cancelled = lambda: bool(cancel_cb and cancel_cb())    # noqa: E731
    surface = vtk.vtkFlyingEdges3D()
    surface.SetValue(0, float(threshold))
    surface.ComputeNormalsOff()      # 後段で計算するほうが安い
    surface.ComputeGradientsOff()
    surface.ComputeScalarsOff()
    out = run(surface, image, "等値面を抽出中…", 0, 30)
    if cancelled() or out.GetNumberOfPoints() == 0:
        return out

    # 間引きは平滑化より先に (逆順だと数百万三角形を平滑化することになり桁違いに遅い)
    if target_triangles and out.GetNumberOfPolys() > target_triangles:
        ratio = 1.0 - float(target_triangles) / float(out.GetNumberOfPolys())
        if fast_decimate:
            deci = vtk.vtkDecimatePro()
            deci.PreserveTopologyOff()
            deci.SplittingOff()
            deci.BoundaryVertexDeletionOn()
        else:
            deci = vtk.vtkQuadricDecimation()
        deci.SetTargetReduction(min(max(ratio, 0.0), 0.98))
        out = run(deci, out, "ポリゴンを削減中…", 30, 75)
        if cancelled():
            return out

    if smooth_iterations > 0:
        smoother = vtk.vtkWindowedSincPolyDataFilter()
        smoother.SetNumberOfIterations(int(smooth_iterations))
        smoother.BoundarySmoothingOff()
        smoother.FeatureEdgeSmoothingOff()
        smoother.SetPassBand(0.1)
        smoother.NonManifoldSmoothingOn()
        smoother.NormalizeCoordinatesOn()   # 収縮を防ぐ (Taubin)
        out = run(smoother, out, "表面を平滑化中…", 75, 88)
        if cancelled():
            return out

    if fill_holes:
        filler = vtk.vtkFillHolesFilter()
        filler.SetHoleSize(10.0)
        out = run(filler, out, "穴を埋めています…", 88, 93)

    normals = vtk.vtkPolyDataNormals()
    normals.SetFeatureAngle(60.0)
    normals.ConsistencyOn()
    normals.SplittingOff()
    return run(normals, out, "法線を計算中…", 92, 100)


def preview_surface(volume: Volume, threshold: float, progress_cb=None, cancel_cb=None):
    """プレビュー用 (縮小 + 三角形数制限)。(polydata, 縮小率, 縮小ボリューム) を返す。"""
    factor = volume.preview_binning()
    small = volume.downsample(factor)
    if progress_cb:
        progress_cb(5, f"プレビュー生成中 (1/{factor} に縮小)…")
    poly = extract_surface(small.to_vtk(), threshold,
                           target_triangles=config.PREVIEW_TARGET_TRIANGLES,
                           fast_decimate=True, progress_cb=progress_cb, cancel_cb=cancel_cb)
    return poly, factor, small


def export_surface(volume: Volume, threshold: float,
                   target_triangles: int = config.EXPORT_TARGET_TRIANGLES,
                   smooth_iterations: int = config.EXPORT_SMOOTH_ITERATIONS,
                   fill_holes: bool = False, high_quality: bool = False,
                   progress_cb=None, cancel_cb=None):
    """書出し用 (フル解像度)。high_quality=True は vtkQuadricDecimation (600 スライス級で 5 分以上)。"""
    return extract_surface(volume.to_vtk(), threshold, target_triangles=target_triangles,
                           smooth_iterations=smooth_iterations, fill_holes=fill_holes,
                           fast_decimate=not high_quality,
                           progress_cb=progress_cb, cancel_cb=cancel_cb)


def polydata_stats(poly) -> dict:
    b = poly.GetBounds()
    n_tri = int(poly.GetNumberOfPolys())
    return {"points": int(poly.GetNumberOfPoints()), "triangles": n_tri,
            "bounds_mm": (b[1] - b[0], b[3] - b[2], b[5] - b[4]),
            "stl_bytes": 84 + n_tri * 50}   # バイナリ STL の理論サイズ
