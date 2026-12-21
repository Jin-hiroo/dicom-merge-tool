"""重複領域のブレンド。

2 つの CT は重なって撮られているため、重複部では両方に値がある。そこを
どう混ぜるかで継ぎ目の見え方が決まる。
"""
from __future__ import annotations

import numpy as np

from app import config

MODE_FEATHER = "feather"
MODE_MAX = "max"
MODE_MEAN = "mean"


def normalize_mode(label: str) -> str:
    """UI のラベル ("feather (推奨)" 等) を内部モード名へ。"""
    low = str(label).lower()
    if low.startswith("max"):
        return MODE_MAX
    if low.startswith("mean"):
        return MODE_MEAN
    return MODE_FEATHER


def seam_axis(bounds_a: np.ndarray, bounds_b: np.ndarray) -> tuple[int, float, float, bool]:
    """継ぎ目の軸と重複区間を求める。

    2 つの AABB が「ずれている」軸 = 重複が相対的に最も薄い軸 を継ぎ目とみなす。
    通常は撮影方向 (Z) になる。Returns (axis 0=x/1=y/2=z, 重複区間 lo, hi (mm),
    座標が小さい側を A が占めているなら True)。
    """
    lo = np.maximum(bounds_a[0], bounds_b[0])
    hi = np.minimum(bounds_a[1], bounds_b[1])
    overlap = np.clip(hi - lo, 0.0, None)
    denom = np.minimum(bounds_a[1] - bounds_a[0], bounds_b[1] - bounds_b[0])
    denom[denom <= 0] = 1.0
    ratio = overlap / denom
    ratio[overlap <= 0] = np.inf    # 重複していない軸は継ぎ目になりえない
    axis = int(np.argmin(ratio))
    if not np.isfinite(ratio[axis]):
        axis = 2  # 重なりがない: Z を既定にして単純連結する
    a_first = bool(bounds_a[0][axis] <= bounds_b[0][axis])
    return axis, float(lo[axis]), float(hi[axis]), a_first


def feather_weights(coords: np.ndarray, lo: float, hi: float, a_first: bool) -> np.ndarray:
    """重複区間にわたって 0→1 の線形 ramp を返す (B の重み)。

    区間の外では 0 または 1 に飽和する。1 次元なので全ボリュームの
    距離変換に比べ桁違いに安い。
    """
    span = hi - lo
    if span <= 1e-9:
        return np.where(coords >= hi, 1.0, 0.0).astype(np.float32)
    w = np.clip((np.asarray(coords, np.float32) - lo) / span, 0.0, 1.0)
    return w if a_first else (1.0 - w)


def blend_slab(a_vals: np.ndarray, a_mask: np.ndarray,
               b_vals: np.ndarray, b_mask: np.ndarray,
               mode: str = MODE_FEATHER,
               weights_b: np.ndarray | None = None,
               out: np.ndarray | None = None) -> np.ndarray:
    """1 スラブ分をブレンドして int16 で返す (out を渡せばそこへ書く)。

    片方にしか値がない領域はその値をそのまま採用し、両方にある領域だけ
    mode に従って混ぜる。どちらにも無い領域は AIR。
    """
    if out is None:
        out = np.empty(a_vals.shape, dtype=np.int16)
    if a_mask.all():            # よくある場合: A がスラブ全面を覆う
        out[...] = a_vals
    else:
        out[...] = config.AIR_HU
        np.copyto(out, a_vals, where=a_mask)
        np.copyto(out, b_vals, where=b_mask & ~a_mask)
    both = a_mask & b_mask
    if both.any():
        # 重複部は float32 で混ぜる (スラブ全体で計算し、重複部だけ書き戻す)
        mixed = a_vals.astype(np.float32)
        bv = b_vals.astype(np.float32)
        if mode == MODE_MAX:
            np.maximum(mixed, bv, out=mixed)
        elif mode == MODE_MEAN or weights_b is None:
            mixed += bv
            mixed *= 0.5
        else:
            w = np.asarray(weights_b, np.float32)
            mixed *= 1.0 - w
            bv *= w
            mixed += bv
        np.clip(mixed, config.HU_MIN, config.HU_MAX, out=mixed)
        np.copyto(out, mixed, where=both, casting="unsafe")
    return out
