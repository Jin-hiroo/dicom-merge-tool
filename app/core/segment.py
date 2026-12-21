"""HU 閾値によるセグメンテーション。

通常は閾値を等値面値として FlyingEdges に直接渡すのが最も安価なので、
マスク配列は「最大連結成分」や「小島除去」が要求された時だけ実体化する。
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy import ndimage

from app import config
from app.core.volume import Volume, new_memmap


def needs_mask(largest_component: bool, min_island_voxels: int) -> bool:
    return bool(largest_component) or int(min_island_voxels) > 0


def _span(any_along: np.ndarray) -> slice:
    idx = np.flatnonzero(any_along)
    return slice(int(idx[0]), int(idx[-1]) + 1)


def clean_volume(volume: Volume, threshold: float,
                 largest_component: bool = False,
                 min_island_voxels: int = 0,
                 scratch_dir=None,
                 progress_cb=None, cancel_cb=None) -> Volume:
    """閾値以上の領域から不要な連結成分を除いた Volume を返す。

    除去した領域は AIR_HU で埋める。二値マスクではなく HU を残すことで、
    マーチングキューブの補間が効き階段状のギザギザを避けられる。
    """
    if not needs_mask(largest_component, min_island_voxels):
        return volume

    if progress_cb:
        progress_cb(5, "閾値マスクを作成中…")
    mask = volume.array >= threshold
    if cancel_cb and cancel_cb():
        return volume

    if progress_cb:
        progress_cb(25, "連結成分をラベリング中…")
    zs = mask.any(axis=(1, 2))
    if not zs.any():
        return volume
    # 空気だけの外周を除いた範囲だけラベリングする。走査順が保たれるので
    # ラベル番号も全体でラベリングした場合と同じになる。
    box = (_span(zs), _span(mask.any(axis=(0, 2))), _span(mask.any(axis=(0, 1))))
    labels, n = ndimage.label(mask[box], structure=ndimage.generate_binary_structure(3, 1))
    del mask
    if cancel_cb and cancel_cb():
        return volume

    if progress_cb:
        progress_cb(55, f"{n} 個の成分を評価中…")
    counts = np.bincount(labels.ravel())
    counts[0] = 0
    keep_ids = [int(counts.argmax())]
    if not largest_component:
        keep_ids = [i for i in range(1, len(counts))
                    if counts[i] >= int(min_island_voxels)] or keep_ids
    lut = None
    if len(keep_ids) > 1:
        lut = np.zeros(len(counts), dtype=bool)
        lut[keep_ids] = True

    if progress_cb:
        progress_cb(75, "不要領域を除去中…")
    out, path = new_memmap(volume.shape_zyx, scratch_dir, prefix="seg")
    nz = volume.shape_zyx[0]
    air = np.int16(config.AIR_HU)
    step = 32
    for z0 in range(0, nz, step):
        if cancel_cb and cancel_cb():
            del out
            Path(path).unlink(missing_ok=True)
            return volume
        z1 = min(z0 + step, nz)
        out[z0:z1] = air
        lz = slice(max(z0, box[0].start), min(z1, box[0].stop))
        if lz.start < lz.stop:
            lab = labels[lz.start - box[0].start:lz.stop - box[0].start]
            keep = lut[lab] if lut is not None else lab == keep_ids[0]
            out[lz, box[1], box[2]] = np.where(keep, volume.array[lz, box[1], box[2]], air)
        if progress_cb and z0 % 32 == 0:
            progress_cb(75 + int(z0 / max(nz, 1) * 25), f"不要領域を除去中… {z0}/{nz}")
    out.flush()
    return Volume(array=out, spacing=volume.spacing, origin=volume.origin,
                  direction=np.array(volume.direction, float).copy(),
                  name=volume.name, meta=dict(volume.meta), path=Path(path))
