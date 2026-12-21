"""セッション保存・復元の検証 (アプリを閉じても作業、特に結合結果の実体が失われないこと)。"""
import json
from dataclasses import dataclass, field

import numpy as np
import pytest

from app.core import session

SETTINGS = {"segment": {"threshold": 321}, "merge": {"blend": "max"}}


@dataclass
class FakeEntry:
    """main_window の SeriesEntry と同じ形の最小オブジェクト。"""
    title: str
    role: str = ""
    merged: bool = False
    volume: object = None
    color: tuple | None = None
    meta: dict = field(default_factory=dict)
    dicom_ref: dict | None = None


@pytest.fixture
def entries(volumes, merged, phantom):
    return [
        FakeEntry(title="PHANTOM A", volume=volumes[0],
                  dicom_ref={"folder": str(phantom["folder_a"]),
                             "series_uid": volumes[0].meta["series_uid"]}),
        FakeEntry(title="結合結果 #1", role="fixed", merged=True, volume=merged,
                  color=(0.90, 0.38, 0.38), meta={"source_count": 2}),
    ]


@pytest.fixture
def saved(entries, tmp_path):
    out = tmp_path / "sess"
    return out, session.save_session(out, entries, SETTINGS, copy_volumes=True)


def test_roundtrip_restores_everything(saved, merged, phantom):
    """★ 結合結果は 1 ボクセルも変わらず戻り、設定・役割・色も戻ること。"""
    out, info = saved
    assert session.is_session(out) and (info["entries"], info["volumes"]) == (2, 1)
    # 明示保存は結合結果の実体だけをコピーする (元シリーズはパス参照)
    copied = list((out / session.VOLUME_SUBDIR).glob("*.raw"))
    assert len(copied) == 1 and copied[0].stat().st_size == merged.nbytes

    data = session.load_session(out)
    assert data["settings"] == SETTINGS and not data["problems"]
    by_title = {e["title"]: e for e in data["entries"]}
    rec, dcm = by_title["結合結果 #1"], by_title["PHANTOM A"]
    back = rec["volume"]
    assert back.shape_zyx == merged.shape_zyx
    for attr in ("spacing", "origin", "direction"):
        assert np.allclose(getattr(back, attr), getattr(merged, attr))
    assert np.array_equal(np.asarray(back.array), np.asarray(merged.array))
    assert rec["role"] == "fixed" and rec["color"] == pytest.approx([0.90, 0.38, 0.38])
    assert dcm["kind"] == "dicom" and dcm["was_loaded"] is True
    assert dcm["dicom"]["folder"] == str(phantom["folder_a"])
    assert dcm["color"] is None     # 色を指定していない行は既定色にフォールバックする


def test_autosave_does_not_copy(entries, tmp_path):
    """自動保存は参照のみ (終了時に一瞬で終わる必要がある)。"""
    out = tmp_path / "auto"
    session.save_session(out, entries, SETTINGS, copy_volumes=False)
    assert not (out / session.VOLUME_SUBDIR).exists()
    assert [e["kind"] for e in session.load_session(out)["entries"]] == ["dicom", "volume"]


@pytest.mark.parametrize("damage, message", [("delete", None), ("truncate", "サイズが合いません")])
def test_broken_volume_is_reported_not_fatal(saved, damage, message):
    """実体が消えたり欠けたりしていても黙って読まず、残りは復元できること。"""
    out, _ = saved
    raw = next((out / session.VOLUME_SUBDIR).glob("*.raw"))
    if damage == "delete":
        raw.unlink()
    else:
        with open(raw, "r+b") as f:
            f.truncate(raw.stat().st_size - 1024)
    data = session.load_session(out)
    assert len(data["problems"]) == 1 and (message is None or message in data["problems"][0])
    assert [e["kind"] for e in data["entries"]] == ["dicom"]


def test_peek_and_version_check(saved, tmp_path):
    out, _ = saved
    info = session.peek(out)
    assert (info["entries"], info["volumes"]) == (2, 1) and "結合結果 #1" in info["titles"]
    assert session.peek(tmp_path / "nope") is None
    p = session.manifest_path(out)
    d = json.loads(p.read_text(encoding="utf-8"))
    d["version"] = session.VERSION + 1
    p.write_text(json.dumps(d), encoding="utf-8")
    with pytest.raises(ValueError, match="新しい形式"):
        session.load_session(out)


def test_manifest_without_color_still_loads(saved):
    """color キーを持たない旧セッションも読めること (後方互換)。"""
    out, _ = saved
    path = session.manifest_path(out)
    data = json.loads(path.read_text(encoding="utf-8"))
    for rec in data["entries"]:
        rec.pop("color", None)
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    restored = session.load_session(out)
    assert not restored["problems"] and all(e["color"] is None for e in restored["entries"])


def test_meta_with_numpy_is_serializable(entries, tmp_path):
    entries[1].meta = {"overlap_mm": np.float32(40.0), "count": np.int64(3),
                       "bounds": np.zeros((2, 3))}
    session.save_session(tmp_path / "sess", entries, SETTINGS)
    meta = [e for e in session.load_session(tmp_path / "sess")["entries"]
            if e["kind"] == "volume"][0]["meta"]
    assert meta["overlap_mm"] == 40.0 and meta["count"] == 3


def test_cleanup_keeps_referenced_scratch(tmp_path):
    """★ 使用中の実体を消さないこと (消すと復元できなくなる)。"""
    orphan, live = tmp_path / "orphan.raw", tmp_path / "in_use.raw"
    for p in (orphan, live):
        p.write_bytes(b"\0" * 64)
    stub = type("StubVolume", (), {"path": live})()
    used = [FakeEntry(title="使用中", merged=True, volume=stub)]
    assert session.cleanup_unused_scratch(used, tmp_path) == 1
    assert not orphan.exists() and live.exists()
