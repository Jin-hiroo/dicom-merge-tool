"""手動位置合わせのための剛体変換 (移動 tx,ty,tz mm と回転 rx,ry,rz 度)。

回転は必ず ``center`` まわり (原点まわりだとモデルが画面外へ吹き飛ぶ)。
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


def _cross(a, b) -> list:
    # np.cross と同じ演算順。3 要素だと np.cross は前処理のほうが重い
    return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]


def inv44(matrix) -> np.ndarray:
    """4x4 アフィン行列の逆行列を余因子 (行どうしの外積) で解く。

    np.linalg.inv は OpenBLAS の並列 LAPACK を通り、QThread の既定スタックでは SIGBUS になる。
    """
    m = np.asarray(matrix, float)
    r0, r1, r2 = m[:3, :3].tolist()
    c0, c1, c2 = _cross(r1, r2), _cross(r2, r0), _cross(r0, r1)
    det = r0[0] * c0[0] + r0[1] * c0[1] + r0[2] * c0[2]
    if abs(det) < 1e-12:
        raise np.linalg.LinAlgError("特異行列のため逆行列を計算できません")
    inv = np.array(list(zip(c0, c1, c2))) / det
    out = np.eye(4)
    out[:3, :3] = inv
    out[:3, 3] = -inv @ m[:3, 3]
    return out


def _rot(axis: int, deg: float) -> np.ndarray:
    c, s = np.cos(np.radians(deg)), np.sin(np.radians(deg))
    m = np.eye(3)
    if axis == 0:
        m[1:, 1:] = [[c, -s], [s, c]]
    elif axis == 1:
        m[0, 0], m[0, 2], m[2, 0], m[2, 2] = c, s, -s, c
    else:
        m[:2, :2] = [[c, -s], [s, c]]
    return m


@dataclass
class RigidTransform:
    tx: float = 0.0
    ty: float = 0.0
    tz: float = 0.0
    rx: float = 0.0
    ry: float = 0.0
    rz: float = 0.0
    center: tuple = (0.0, 0.0, 0.0)
    base: np.ndarray = field(default_factory=lambda: np.eye(4))

    def rotation(self) -> np.ndarray:
        return _rot(2, self.rz) @ _rot(1, self.ry) @ _rot(0, self.rx)

    def matrix(self) -> np.ndarray:
        """Moving を世界座標で動かす 4x4。base(初期配置) の上に乗る。"""
        c = np.asarray(self.center, float)
        r = self.rotation()
        m = np.eye(4)
        m[:3, :3] = r
        m[:3, 3] = c - r @ c + np.array([self.tx, self.ty, self.tz], float)
        return m @ np.asarray(self.base, float)

    def translate(self, axis: str, delta: float) -> None:
        setattr(self, f"t{axis}", getattr(self, f"t{axis}") + float(delta))

    def rotate(self, axis: str, delta: float) -> None:
        cur = getattr(self, f"r{axis}") + float(delta)
        setattr(self, f"r{axis}", (cur + 180.0) % 360.0 - 180.0)

    def reset(self) -> None:
        self.tx = self.ty = self.tz = self.rx = self.ry = self.rz = 0.0

    def values(self) -> dict:
        return {k: getattr(self, k) for k in ("tx", "ty", "tz", "rx", "ry", "rz")}

    def set_values(self, **kw) -> None:
        for k, v in kw.items():
            if hasattr(self, k):
                setattr(self, k, float(v))

    def describe(self) -> str:
        return (f"移動 ({self.tx:+.2f}, {self.ty:+.2f}, {self.tz:+.2f}) mm   "
                f"回転 ({self.rx:+.2f}, {self.ry:+.2f}, {self.rz:+.2f})°")

    def to_vtk_transform(self):
        import vtk
        t = vtk.vtkTransform()
        t.SetMatrix([float(v) for v in self.matrix().ravel()])
        return t


class UndoStack:
    """位置合わせ操作の Undo/Redo。"""

    def __init__(self, limit: int = 200):
        self._undo, self._redo, self._limit = [], [], limit

    def push(self, state: dict) -> None:
        self._undo.append(dict(state))
        if len(self._undo) > self._limit:
            self._undo.pop(0)
        self._redo.clear()

    def undo(self, current: dict) -> dict | None:
        return _swap(self._undo, self._redo, current)

    def redo(self, current: dict) -> dict | None:
        return _swap(self._redo, self._undo, current)

    def clear(self) -> None:
        self._undo.clear()
        self._redo.clear()

    can_undo = property(lambda self: bool(self._undo))
    can_redo = property(lambda self: bool(self._redo))


def _swap(src: list, dst: list, current: dict) -> dict | None:
    if not src:
        return None
    dst.append(dict(current))
    return src.pop()


def initial_placement(fixed, moving, mode: str = "dicom") -> np.ndarray:
    """Moving の初期配置 4x4 ("dicom": 恒等、"centroid": 中心合わせ、"stack_z": Z に積む)。"""
    m = np.eye(4)
    if mode == "centroid":
        m[:3, 3] = fixed.center_world() - moving.center_world()
    elif mode == "stack_z":
        fb, mb = fixed.world_bounds(), moving.world_bounds()
        m[:2, 3] = fb.mean(axis=0)[:2] - mb.mean(axis=0)[:2]
        m[2, 3] = fb[1, 2] - mb[0, 2]
    return m
