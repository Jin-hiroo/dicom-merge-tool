"""セッションの保存と復元。

自動保存はマニフェストだけ (実体は scratch のまま)、明示保存は結合結果の実体もコピーする。
元 DICOM はフォルダと SeriesInstanceUID で参照し、結合結果は必ず実体を保存する。
"""
from __future__ import annotations

import datetime
import json
import shutil
from contextlib import suppress
from pathlib import Path

import numpy as np

from app import config
from app.core.volume import Volume

FORMAT = "head3Dv1-session"
VERSION = 1
MANIFEST = "session.json"
VOLUME_SUBDIR = "volumes"

SESSIONS_DIR = config.PROJECT_ROOT / "sessions"
AUTOSAVE_DIR = SESSIONS_DIR / "_autosave"


def volume_to_dict(volume: Volume, file_ref: str) -> dict:
    return {"file": file_ref, "dtype": str(np.dtype(volume.array.dtype)),
            "shape_zyx": [int(v) for v in volume.shape_zyx],
            "spacing": [float(v) for v in volume.spacing],
            "origin": [float(v) for v in volume.origin],
            "direction": np.asarray(volume.direction, float).tolist(),
            "name": volume.name, "meta": _jsonable(volume.meta)}


def volume_from_dict(d: dict, base_dir: Path) -> Volume:
    path = Path(base_dir) / d["file"]       # 絶対パスならそのまま
    if not path.exists():
        raise FileNotFoundError(f"ボリューム実体が見つかりません: {path}")
    shape = tuple(int(v) for v in d["shape_zyx"])
    expected = int(np.prod(shape)) * np.dtype(d["dtype"]).itemsize
    actual = path.stat().st_size
    if actual != expected:
        raise ValueError(f"ボリューム実体のサイズが合いません ({path.name}): "
                         f"{actual} バイト / 期待 {expected} バイト")
    return Volume(
        array=np.memmap(path, dtype=np.dtype(d["dtype"]), mode="r+", shape=shape),
        spacing=tuple(float(v) for v in d["spacing"]),
        origin=tuple(float(v) for v in d["origin"]),
        direction=np.array(d["direction"], float),
        name=d.get("name", "volume"), meta=dict(d.get("meta") or {}), path=path)


def _jsonable(obj):
    """numpy 型が混ざっていても JSON にできる形へ落とす。"""
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if obj is None or isinstance(obj, (str, int, float, bool)):
        return obj
    return str(obj)


def save_session(folder, entries, settings: dict, copy_volumes: bool = True,
                 progress_cb=None, cancel_cb=None) -> dict | None:
    """entries (title, role, merged, volume, dicom_ref, meta, color を持つ) を保存する。

    copy_volumes=False (自動保存) なら結合結果は scratch 上の絶対パスを参照する。
    """
    progress_cb = progress_cb or (lambda *_: None)
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    vol_dir = folder / VOLUME_SUBDIR
    if copy_volumes:
        vol_dir.mkdir(exist_ok=True)
    n_copy = sum(map(_needs_volume, entries)) if copy_volumes else 0
    records, done = [], 0

    for entry in entries:
        if cancel_cb and cancel_cb():
            return None
        color = getattr(entry, "color", None)   # color を持たない簡易エントリもある
        rec = {"title": entry.title, "role": entry.role, "merged": bool(entry.merged),
               "color": [float(c) for c in color] if color else None,
               "meta": _jsonable(entry.meta)}
        if _needs_volume(entry):
            src = Path(entry.volume.path)
            if copy_volumes:
                progress_cb(int(done / max(n_copy, 1) * 90), f"ボリュームを保存中… {entry.title}")
                dst = vol_dir / src.name
                if src.resolve() != dst.resolve():
                    shutil.copy2(src, dst)
                ref = f"{VOLUME_SUBDIR}/{dst.name}"
                done += 1
            else:
                ref = str(src.resolve())
            rec.update(kind="volume", volume=volume_to_dict(entry.volume, ref))
        elif entry.dicom_ref:
            rec.update(kind="dicom", dicom=dict(entry.dicom_ref),
                       was_loaded=entry.volume is not None)
        else:
            continue
        records.append(rec)

    manifest = {"format": FORMAT, "version": VERSION,
                "saved_at": datetime.datetime.now().isoformat(timespec="seconds"),
                "self_contained": bool(copy_volumes),
                "settings": _jsonable(settings), "entries": records}
    progress_cb(95, "マニフェストを書き出し中…")
    # 途中で落ちても壊れたマニフェストを残さないよう一時ファイル経由で置き換える
    tmp = folder / (MANIFEST + ".tmp")
    tmp.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(folder / MANIFEST)
    progress_cb(100, "セッションを保存しました")
    return {"folder": str(folder), "entries": len(records),
            "volumes": sum(1 for r in records if r["kind"] == "volume"),
            "self_contained": bool(copy_volumes),
            "bytes": sum(p.stat().st_size for p in folder.rglob("*") if p.is_file())}


def _needs_volume(entry) -> bool:
    return bool(entry.merged and entry.volume is not None
                and getattr(entry.volume, "path", None))


def manifest_path(folder) -> Path:
    return Path(folder) / MANIFEST


def _read_manifest(folder) -> dict | None:
    try:
        d = json.loads(manifest_path(folder).read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return None
    return d if d.get("format") == FORMAT else None


def is_session(folder) -> bool:
    return _read_manifest(folder) is not None


def peek(folder) -> dict | None:
    """復元を促す前に概要だけ読む。"""
    d = _read_manifest(folder)
    if d is None:
        return None
    entries = d.get("entries", [])
    return {"folder": str(folder), "saved_at": d.get("saved_at", ""),
            "entries": len(entries),
            "volumes": sum(1 for e in entries if e.get("kind") == "volume"),
            "self_contained": bool(d.get("self_contained")),
            "titles": [e.get("title", "") for e in entries]}


def load_session(folder, progress_cb=None, cancel_cb=None) -> dict:
    """セッションを読み込む。復元できなかった項目は例外にせず ``problems`` に積む。"""
    progress_cb = progress_cb or (lambda *_: None)
    folder = Path(folder)
    data = _read_manifest(folder)
    if data is None:
        raise ValueError(f"セッションではありません: {folder}")
    if int(data.get("version", 0)) > VERSION:
        raise ValueError(
            f"このセッションは新しい形式です (version {data.get('version')})。"
            f"アプリを更新してください。")

    records = data.get("entries", [])
    restored, problems = [], []
    for i, rec in enumerate(records):
        if cancel_cb and cancel_cb():
            return {"cancelled": True, "entries": [], "problems": problems,
                    "settings": data.get("settings", {})}
        progress_cb(int(i / max(len(records), 1) * 100),
                    f"セッションを復元中… {rec.get('title', '')}")
        try:
            if rec.get("kind") == "volume":
                volume = volume_from_dict(rec["volume"], folder)
                restored.append({"kind": "volume", "title": rec.get("title", volume.name),
                                 "role": rec.get("role", ""), "merged": True,
                                 "volume": volume, "color": rec.get("color"),
                                 "meta": rec.get("meta", {})})
            elif rec.get("kind") == "dicom":
                restored.append({"kind": "dicom", "title": rec.get("title", ""),
                                 "role": rec.get("role", ""), "merged": False,
                                 "dicom": rec.get("dicom", {}),
                                 "was_loaded": bool(rec.get("was_loaded")),
                                 "color": rec.get("color"), "meta": rec.get("meta", {})})
        except (FileNotFoundError, ValueError, OSError) as exc:
            problems.append(f"{rec.get('title', '(無題)')}: {exc}")

    progress_cb(100, "セッションを復元しました")
    return {"cancelled": False, "folder": str(folder), "saved_at": data.get("saved_at", ""),
            "settings": data.get("settings", {}), "entries": restored,
            "problems": problems}


def scratch_files_in_use(entries) -> set:
    """セッションが参照している scratch 上のファイル (これ以外は掃除してよい)。"""
    return {Path(p).resolve() for e in entries
            if (p := getattr(getattr(e, "volume", None), "path", None))}


def cleanup_unused_scratch(entries, scratch_dir=None) -> int:
    """参照されていない scratch ファイルだけ削除する。"""
    scratch_dir = Path(scratch_dir or config.SCRATCH_DIR)
    if not scratch_dir.exists():
        return 0
    keep = scratch_files_in_use(entries)
    n = 0
    for p in scratch_dir.glob("*.raw"):
        if p.resolve() not in keep:
            with suppress(OSError):
                p.unlink()
                n += 1
    return n
