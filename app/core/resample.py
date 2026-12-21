"""共通グリッドへのリサンプルとボリューム融合。

「結合」の本体。位置合わせ済みの 2 つのボリュームを、患者座標系に
軸平行な共通グリッド上でボクセル単位に融合し、新しい Volume を返す。

メモリ対策として出力 Z スラブ単位で処理し、結果は memmap に直接書く。
出力全体を RAM に持たないので 500 スライス超でも安全。
"""
from __future__ import annotations

import traceback
from pathlib import Path

import numpy as np
import vtk
from vtkmodules.util import numpy_support

from app import config
from app.core import blend as blend_mod
from app.core.dicom_io import PATIENT_STUDY_FIELDS
from app.core.memory import fit_spacing_to_budget, human, volume_bytes
from app.core.transform import inv44
from app.core.volume import Volume, new_memmap


class Sampler:
    """1 つのボリュームを出力グリッドへ線形補間で取り出す。

    vtkImageReslice の DirectionMatrix 対応はバージョン差があるため頼らず、
    origin=0 / 単位方向の画像を使い、真のアフィンは行列側へ折り込む。
    有効領域 (入力の内側) は reslice が出すステンシルから得る。全 255 の
    ボリュームを別に補間して判定するのと同じ結果で、補間は半分で済む。
    """

    def __init__(self, volume: Volume, grid: dict,
                 world_transform: np.ndarray | None = None, plane: np.ndarray | None = None):
        # 出力世界座標 → T^-1 で元の患者座標 → A^-1 でボクセル添字 → spacing 倍
        m = np.diag([*map(float, volume.spacing), 1.0]) @ inv44(volume.affine)
        if world_transform is not None:
            m = m @ inv44(world_transform)
        if plane is not None:
            m = m @ plane
        mat = vtk.vtkMatrix4x4()
        mat.DeepCopy(m.ravel())
        self.grid = grid
        self.reslice = r = vtk.vtkImageReslice()
        r.SetInputData(volume.to_vtk(plain=True))
        r.SetResliceAxes(mat)
        r.SetOutputOrigin(*[float(v) for v in grid["origin"]])
        r.SetOutputSpacing(*[float(v) for v in grid["spacing"]])
        r.SetBackgroundLevel(float(config.AIR_HU))
        r.SetInterpolationModeToLinear()
        r.AutoCropOutputOff()
        r.GenerateStencilOutputOn()

    def slab(self, z0: int, z1: int) -> tuple[np.ndarray, np.ndarray]:
        """出力 z0..z1 (両端含む) の (HU 値 int16, 有効マスク bool)。"""
        nx, ny, _ = self.grid["dims"]
        shape = (z1 - z0 + 1, ny, nx)
        self.reslice.SetOutputExtent(0, nx - 1, 0, ny - 1, z0, z1)
        self.reslice.Update()
        vals = numpy_support.vtk_to_numpy(
            self.reslice.GetOutput().GetPointData().GetScalars()).reshape(shape)
        # ステンシルの読み出しは毎回作り直す (使い回すと前回の範囲が残る)
        s2i = vtk.vtkImageStencilToImage()
        s2i.SetInputData(self.reslice.GetStencilOutput())
        s2i.SetInsideValue(1)
        s2i.SetOutsideValue(0)
        s2i.SetOutputScalarTypeToUnsignedChar()
        s2i.Update()
        mask = numpy_support.vtk_to_numpy(s2i.GetOutput().GetPointData().GetScalars())
        return vals, mask.reshape(shape).view(bool)


# ----------------------------------------------------------------------
def compute_output_grid(fixed: Volume, moving: Volume,
                        transform: np.ndarray | None = None,
                        spacing_override=None,
                        budget_bytes: int = config.MAX_VOLUME_BYTES) -> dict:
    """融合結果を載せる軸平行グリッドを決める。

    spacing は既定で「細かいほう」を採用し、予算超過なら収まるまで粗くする。
    """
    fb = fixed.world_bounds()
    mb = moving.world_bounds(transform)
    bounds = np.stack([np.minimum(fb[0], mb[0]), np.maximum(fb[1], mb[1])])

    if spacing_override is not None:
        spacing = np.asarray(spacing_override, float)
    else:
        spacing = np.minimum(np.asarray(fixed.spacing, float),
                             np.asarray(moving.spacing, float))
    spacing, dims, adjusted, scale = fit_spacing_to_budget(
        bounds, spacing, budget_bytes=budget_bytes, itemsize=2)

    note = ""
    if adjusted:
        note = (f"メモリ上限のため出力解像度を "
                f"({spacing[0]:.3f}, {spacing[1]:.3f}, {spacing[2]:.3f}) mm "
                f"に調整しました (元の {scale:.2f} 倍)")
    return {
        "origin": tuple(float(v) for v in bounds[0]),
        "spacing": tuple(float(v) for v in spacing),
        "dims": tuple(int(v) for v in dims),
        "bounds": bounds,
        "adjusted": adjusted,
        "note": note,
        "bytes": volume_bytes((dims[2], dims[1], dims[0]), 2),
        "fixed_bounds": fb,
        "moving_bounds": mb,
    }


def describe_grid(grid: dict) -> str:
    nx, ny, nz = grid["dims"]
    sx, sy, sz = grid["spacing"]
    return (f"{nx} x {ny} x {nz} ボクセル / "
            f"{sx:.3f} x {sy:.3f} x {sz:.3f} mm / {human(grid['bytes'])}")


# ----------------------------------------------------------------------
def merge_volumes(fixed: Volume, moving: Volume,
                  transform: np.ndarray | None = None,
                  mode: str = blend_mod.MODE_FEATHER,
                  spacing_override=None,
                  scratch_dir=None,
                  name: str | None = None,
                  progress_cb=None, cancel_cb=None) -> tuple[Volume | None, dict]:
    """2 つのボリュームを融合し、新しい Volume を返す。

    Returns (volume | None, info)。キャンセル時は (None, info)。
    """
    grid = compute_output_grid(fixed, moving, transform,
                               spacing_override=spacing_override)
    nx, ny, nz = grid["dims"]
    if progress_cb:
        progress_cb(0, f"出力グリッド: {describe_grid(grid)}")

    sample_a = Sampler(fixed, grid)
    sample_b = Sampler(moving, grid, transform)
    # feather 用の 1 次元 ramp を継ぎ目の軸に沿って用意する
    axis, lo, hi, a_first = blend_mod.seam_axis(grid["fixed_bounds"],
                                                grid["moving_bounds"])
    out, path = new_memmap((nz, ny, nx), scratch_dir, prefix="merged")
    slab = max(1, int(config.RESLICE_SLAB_SLICES))
    cancelled = False
    try:
        for z0 in range(0, nz, slab):
            if cancel_cb and cancel_cb():
                cancelled = True
                break
            z1 = min(z0 + slab - 1, nz - 1)
            if progress_cb:
                progress_cb(int(z0 / max(nz, 1) * 100),
                            f"ボリュームを融合中… {z0}/{nz} スライス")
            weights = None
            if mode == blend_mod.MODE_FEATHER:
                weights = _slab_weights(axis, lo, hi, a_first, grid, z0, z1)
            blend_mod.blend_slab(*sample_a.slab(z0, z1), *sample_b.slab(z0, z1),
                                 mode=mode, weights_b=weights, out=out[z0:z1 + 1])
        out.flush()
    except Exception as exc:
        traceback.clear_frames(exc.__traceback__)     # memmap のビューを放す (Windows)
        del out
        Path(path).unlink(missing_ok=True)
        raise

    info = {"grid": grid, "seam_axis": "xyz"[axis],
            "overlap_mm": max(0.0, hi - lo), "note": grid["note"]}
    if cancelled:
        del out
        Path(path).unlink(missing_ok=True)
        return None, info
    if progress_cb:
        progress_cb(100, "融合が完了しました")

    # 結合を重ねても患者・検査の同一性が失われないよう Fixed 側から引き継ぐ。
    # DICOM 書き出しのときにここが空だと、別患者のデータに見えてしまう。
    meta = {k: fixed.meta.get(k) or moving.meta.get(k, "") for k in PATIENT_STUDY_FIELDS}
    meta.update({
        "merged_from": [fixed.name, moving.name],
        "source_names": (list(fixed.meta.get("source_names", [fixed.name]))
                         + list(moving.meta.get("source_names", [moving.name]))),
        "blend_mode": mode,
        "overlap_mm": info["overlap_mm"],
        "seam_axis": info["seam_axis"],
    })
    merged = Volume(array=out, spacing=grid["spacing"], origin=grid["origin"],
                    direction=np.eye(3), name=name or f"{fixed.name} + {moving.name}",
                    meta=meta, path=Path(path))
    return merged, info


def _slab_weights(axis: int, lo: float, hi: float, a_first: bool,
                  grid: dict, z0: int, z1: int) -> np.ndarray:
    """スラブ内の各ボクセルに対する B の重み。(nz, ny, nx) へ放送できる形で返す。"""
    n = (z1 + 1 - z0, grid["dims"][1], grid["dims"][0])[2 - axis]
    start = z0 if axis == 2 else 0
    coords = (np.asarray(grid["origin"], float)[axis] + np.asarray(grid["spacing"], float)[axis]
              * np.arange(start, start + n, dtype=np.float32))
    shape = [1, 1, 1]
    shape[2 - axis] = n
    return blend_mod.feather_weights(coords, lo, hi, a_first).reshape(shape)


# ----------------------------------------------------------------------
# 2D 直交スライスのサンプリング (位置合わせ補助ビュー用)
# ----------------------------------------------------------------------
# 出力の (u, v, w) をどの世界軸に割り当てるか。w がスライス法線。
_PLANE_AXES = {
    2: (0, 1, 2),   # axial   : u=x, v=y, w=z
    1: (0, 2, 1),   # coronal : u=x, v=z, w=y
    0: (1, 2, 0),   # sagittal: u=y, v=z, w=x
}


def plane_extent(bounds: np.ndarray, axis: int) -> tuple:
    """面内 2 軸の (min_u, max_u, min_v, max_v)。"""
    au, av, _ = _PLANE_AXES[axis]
    return (float(bounds[0][au]), float(bounds[1][au]),
            float(bounds[0][av]), float(bounds[1][av]))


def sample_plane(volume: Volume, axis: int, position: float,
                 bounds: np.ndarray, width: int, height: int,
                 world_transform: np.ndarray | None = None):
    """任意の直交平面上でボリュームをサンプルし (値, 有効マスク) を返す。

    2D 重ね合わせビュー用。1 枚ぶんなので毎フレーム呼んでも軽い。
    """
    min_u, max_u, min_v, max_v = plane_extent(bounds, axis)
    su = (max_u - min_u) / max(width - 1, 1)
    sv = (max_v - min_v) / max(height - 1, 1)
    # スライス空間 (u,v,w) → 世界 (x,y,z) の置換行列
    plane = np.zeros((4, 4))
    plane[list(_PLANE_AXES[axis]) + [3], [0, 1, 2, 3]] = 1.0
    grid = {"origin": (min_u, min_v, float(position)),
            "spacing": (su if su > 0 else 1.0, sv if sv > 0 else 1.0, 1.0),
            "dims": (width, height, 1)}
    vals, mask = Sampler(volume, grid, world_transform, plane).slab(0, 0)
    return vals[0], mask[0]
