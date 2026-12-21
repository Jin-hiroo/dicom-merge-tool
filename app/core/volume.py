"""CT ボリュームのデータモデル。

配列は常に (nz, ny, nx) の C 連続・int16(HU)。実体は scratch 上の
numpy.memmap なので、RAM に全展開せずに扱える。

世界座標は DICOM 患者座標系 (LPS, mm)。
    patient = direction @ diag(spacing) @ (i, j, k) + origin
ここで i が x 方向(列方向/最速変化), j が y 方向(行方向), k が z 方向(スライス)。
"""
from __future__ import annotations

import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from app import config


@dataclass
class Volume:
    array: np.ndarray            # (nz, ny, nx) int16, HU
    spacing: tuple               # (sx, sy, sz) mm
    origin: tuple                # ボクセル(0,0,0)中心の患者座標 (mm)
    direction: np.ndarray        # 3x3, 各列が i/j/k 軸の単位方向ベクトル
    name: str = "volume"
    meta: dict = field(default_factory=dict)
    path: Path | None = None     # memmap の実体 (あれば)

    @property
    def shape_zyx(self) -> tuple:
        return tuple(int(v) for v in self.array.shape)

    @property
    def shape_xyz(self) -> tuple:
        return self.shape_zyx[::-1]

    @property
    def nbytes(self) -> int:
        return int(self.array.size * self.array.dtype.itemsize)

    @property
    def affine(self) -> np.ndarray:
        """(i,j,k,1) -> (x,y,z,1) の 4x4 アフィン。"""
        m = np.eye(4)
        m[:3, :3] = np.asarray(self.direction, float) @ np.diag(self.spacing)
        m[:3, 3] = self.origin
        return m

    def index_to_world(self, ijk: np.ndarray) -> np.ndarray:
        ijk = np.atleast_2d(np.asarray(ijk, float))
        return ijk @ self.affine[:3, :3].T + np.asarray(self.origin, float)

    def corners_world(self) -> np.ndarray:
        """ボリューム 8 隅の患者座標 (8,3)。"""
        nx, ny, nz = self.shape_xyz
        c = np.array([[i, j, k] for i in (0, nx - 1) for j in (0, ny - 1)
                      for k in (0, nz - 1)], float)
        return self.index_to_world(c)

    def world_bounds(self, transform: np.ndarray | None = None) -> np.ndarray:
        """軸平行バウンディングボックス [[xmin,ymin,zmin],[xmax,ymax,zmax]]。

        transform を渡すとその 4x4 剛体変換を適用した後の範囲を返す。
        """
        pts = self.corners_world()
        if transform is not None:
            t = np.asarray(transform, float)
            pts = pts @ t[:3, :3].T + t[:3, 3]
        return np.stack([pts.min(axis=0), pts.max(axis=0)])

    def center_world(self, transform: np.ndarray | None = None) -> np.ndarray:
        return self.world_bounds(transform).mean(axis=0)

    # ------------------------------------------------------------------
    def preview_binning(self, target_bytes: int = config.PREVIEW_VOLUME_BYTES) -> int:
        """プレビュー用の等方ビニング係数を返す (1 以上の整数)。"""
        from app.core.memory import binning_for_budget
        return binning_for_budget(self.shape_zyx, self.array.dtype.itemsize, target_bytes)

    def downsample(self, factor: int, name_suffix: str = " (preview)") -> "Volume":
        """factor でビニング(平均)したボリュームを新規に返す。

        平均を取ることで単純な間引きより表面が滑らかになる。factor==1 なら自身を返す。
        """
        if factor <= 1:
            return self
        f = factor
        nz, ny, nx = self.array.shape
        cz, cy, cx = max(nz // f, 1), max(ny // f, 1), max(nx // f, 1)
        out = np.empty((cz, cy, cx), dtype=np.int16)

        def bin_slab(z0):
            # 整数で合計してから float32 で割る (float32 の平均と同じ値になる)
            z1 = min(z0 + step, cz)
            blk = self.array[z0 * f:z1 * f, :cy * f, :cx * f]
            nzs = min(f, blk.shape[0])      # nz < f のときだけ f 未満
            s = _sum_every(_sum_every(_sum_every(blk, f, 0, nzs), f, 1), f, 2)
            mean = s.astype(np.float32) / np.float32(nzs * f * f)
            out[z0:z1] = np.clip(mean, config.HU_MIN, config.HU_MAX)

        # z スラブ単位で処理してメモリを抑える。numpy は GIL を外すのでスレッドで並べる
        step = max(1, 32 // f)
        with ThreadPoolExecutor(4) as pool:
            list(pool.map(bin_slab, range(0, cz, step)))
        new_spacing = tuple(float(s) * f for s in self.spacing)
        # ビニング後のボクセル中心は元の factor 個のボクセル中心の平均位置になる
        shift = (f - 1) / 2.0
        new_origin = tuple(self.index_to_world(np.array([[shift] * 3]))[0])
        return Volume(array=out, spacing=new_spacing, origin=new_origin,
                      direction=np.array(self.direction, float).copy(),
                      name=self.name + name_suffix, meta=dict(self.meta))

    # ------------------------------------------------------------------
    def to_vtk(self, plain: bool = False):
        """メモリを共有する vtkImageData を返す。

        plain=True なら origin=0・単位方向にする (リサンプル用。真のアフィンは
        変換側へ折り込む)。返り値は ``_numpy_ref`` で元配列を握り、GC による
        解放でダングリングポインタにならないようにしている。
        """
        import vtk
        from vtkmodules.util import numpy_support

        arr = np.ascontiguousarray(self.array)
        img = vtk.vtkImageData()
        img.SetDimensions(*self.shape_xyz)
        img.SetSpacing(*[float(s) for s in self.spacing])
        if not plain:
            img.SetOrigin(*[float(o) for o in self.origin])
            img.SetDirectionMatrix(*np.asarray(self.direction, float).ravel())
        vtk_arr = numpy_support.numpy_to_vtk(arr.ravel(), deep=0,
                                             array_type=vtk.VTK_SHORT)
        vtk_arr.SetName("HU")
        img.GetPointData().SetScalars(vtk_arr)
        img._numpy_ref = arr        # noqa: SLF001 - GC 回避のため意図的
        img._vtk_arr_ref = vtk_arr  # noqa: SLF001
        return img


def _sum_every(a, f: int, axis: int, n: int | None = None) -> np.ndarray:
    """axis 方向に f 個おきの要素を int32 で足し合わせる (先頭 n 個ぶん)。"""
    def take(i):
        return np.asarray(a[(slice(None),) * axis + (slice(i, None, f),)])
    s = take(0).astype(np.int32)
    for i in range(1, n or f):
        s += take(i)
    return s


def new_memmap(shape_zyx: tuple, scratch_dir: Path | None = None,
               prefix: str = "vol", dtype=np.int16) -> tuple[np.memmap, Path]:
    """scratch 上に memmap を新規作成して (配列, パス) を返す。"""
    scratch_dir = Path(scratch_dir or config.SCRATCH_DIR)
    scratch_dir.mkdir(parents=True, exist_ok=True)
    path = scratch_dir / f"{prefix}_{uuid.uuid4().hex[:10]}.raw"
    arr = np.memmap(path, dtype=dtype, mode="w+", shape=tuple(int(s) for s in shape_zyx))
    return arr, path
