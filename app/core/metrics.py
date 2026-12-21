"""位置合わせの客観指標。SurfaceMetric は表面点の最近傍距離 (ライブ更新向き)、
dice_score() はボクセル単位の Dice 係数 (厳密だが重いのでオンデマンド)。
"""
from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

from app import config


def _surface_points(poly, n: int, seed: int) -> np.ndarray:
    """表面点 (最大 n 点を無作為に選ぶ)。"""
    from vtkmodules.util import numpy_support
    if poly is None or poly.GetNumberOfPoints() == 0:
        return np.zeros((0, 3), float)
    pts = numpy_support.vtk_to_numpy(poly.GetPoints().GetData()).astype(np.float64)
    if len(pts) <= n:
        return pts
    return pts[np.random.default_rng(seed).choice(len(pts), n, replace=False)]


class SurfaceMetric:
    """Fixed の表面に KD木を一度だけ張り、変換した Moving 表面との距離を評価する。"""

    def __init__(self, fixed_poly, moving_poly, n_points: int = config.METRIC_SAMPLE_POINTS):
        self._fixed_pts = _surface_points(fixed_poly, n_points, seed=1)
        self._moving_pts = _surface_points(moving_poly, n_points, seed=2)
        self._tree = cKDTree(self._fixed_pts) if len(self._fixed_pts) else None
        f = self._fixed_pts
        self._fixed_bounds = np.stack([f.min(axis=0), f.max(axis=0)]) if len(f) else None

    @property
    def ready(self) -> bool:
        return self._tree is not None and len(self._moving_pts) > 0

    def evaluate(self, transform: np.ndarray | None = None) -> dict:
        """変換後の Moving 表面と Fixed 表面の距離。非重複部は無関係なので重複領域の点だけを見る。"""
        empty = {"mean_mm": float("nan"), "median_mm": float("nan"),
                 "rms_mm": float("nan"), "n_overlap": 0, "coverage": 0.0}
        if not self.ready:
            return empty
        pts = self._moving_pts
        if transform is not None:
            t = np.asarray(transform, float)
            pts = pts @ t[:3, :3].T + t[:3, 3]
        b = self._fixed_bounds
        inside = np.all((pts >= b[0] - 1e-6) & (pts <= b[1] + 1e-6), axis=1)
        n_in = int(np.count_nonzero(inside))
        if n_in == 0:
            return empty
        d, _ = self._tree.query(pts[inside], k=1, workers=-1)
        return {"mean_mm": float(np.mean(d)), "median_mm": float(np.median(d)),
                "rms_mm": float(np.sqrt(np.mean(d ** 2))), "n_overlap": n_in,
                "coverage": float(n_in / len(pts))}

    @staticmethod
    def format(result: dict) -> str:
        if not result or result.get("n_overlap", 0) == 0:
            return "重なりなし \u2014 まだ 2 つが離れています"
        return (f"重なり誤差 平均 {result['mean_mm']:.2f} mm / "
                f"RMS {result['rms_mm']:.2f} mm "
                f"(重複点 {result['n_overlap']:,} / 被覆 {result['coverage']*100:.0f}%)")


def dice_score(fixed, moving, threshold: float, transform: np.ndarray | None = None,
               max_dim: int = 128, progress_cb=None, cancel_cb=None) -> dict:
    """重複領域のボクセル Dice 係数。粗いグリッド (既定 128^3 以下) で計算する。"""
    from app.core.resample import Sampler
    progress_cb = progress_cb or (lambda *_: None)
    fb, mb = fixed.world_bounds(), moving.world_bounds(transform)
    lo, hi = np.maximum(fb[0], mb[0]), np.minimum(fb[1], mb[1])
    if np.any(hi <= lo):
        return {"dice": 0.0, "overlap_voxels": 0, "note": "重なりがありません"}

    extent = hi - lo
    spacing = np.maximum(extent / float(max_dim), 1e-3)
    dims = np.maximum(np.floor(extent / spacing).astype(int) + 1, 1)
    grid = {"origin": tuple(lo), "spacing": tuple(spacing),
            "dims": (int(dims[0]), int(dims[1]), int(dims[2]))}
    progress_cb(20, "Dice 係数を計算中…")

    sample_a, sample_b = Sampler(fixed, grid), Sampler(moving, grid, transform)
    nz = grid["dims"][2]
    inter = a_count = b_count = 0
    # 1 スライスずつだと VTK のスレッド起動が支配的になるので数十枚ずつ引く
    step = 32
    for z0 in range(0, nz, step):
        if cancel_cb and cancel_cb():
            return {"dice": float("nan"), "overlap_voxels": 0, "note": "中断されました"}
        progress_cb(20 + int(z0 / max(nz, 1) * 75), "Dice 係数を計算中…")
        z1 = min(z0 + step, nz) - 1
        a, b = (m & (v >= threshold) for v, m in (sample_a.slab(z0, z1), sample_b.slab(z0, z1)))
        inter += int(np.count_nonzero(a & b))
        a_count += int(np.count_nonzero(a))
        b_count += int(np.count_nonzero(b))

    denom = a_count + b_count
    dice = (2.0 * inter / denom) if denom else 0.0
    return {"dice": dice, "overlap_voxels": inter,
            "note": f"Dice = {dice:.4f} (重複ボクセル {inter:,})"}
