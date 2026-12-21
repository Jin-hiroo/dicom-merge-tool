"""SeriesPanel の描き直しが、不要なプレビュー再生成を招かないこと。"""
import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
QtWidgets = pytest.importorskip("PyQt5.QtWidgets")


@pytest.fixture(scope="module")
def app():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


def _panel(titles):
    from app.ui.series_panel import SeriesEntry, SeriesPanel
    p = SeriesPanel()
    p.add_entries([SeriesEntry(title=t) for t in titles])
    p.list.setCurrentRow(0)
    seen = []
    p.selection_changed.connect(seen.append)
    return p, seen


def test_redraws_do_not_signal_selection(app):
    p, seen = _panel("AB")
    changed = []
    p.color_changed.connect(changed.append)
    p._apply_color((1.0, 0.0, 0.0))
    p.refresh()
    p.set_preview_entry(p.entries[0])
    assert changed == [0]
    assert seen == []
    p.deleteLater()


@pytest.mark.parametrize("titles, row, before, after, current", [
    ("AB", 1, [1], [0], "A"),   # 選んでいた行が消えたら、選ばれているシリーズが変わるので知らせる
    ("AB", 0, [], [0], "B"),    # A を選んだまま A を消すと B が選ばれる
    ("A", 0, [], [-1], None),   # 最後の 1 件を消すと選択なしを知らせる
])
def test_selection_signals_when_entry_changes(app, titles, row, before, after, current):
    p, seen = _panel(titles)
    p.list.setCurrentRow(row)
    assert seen == before
    seen.clear()
    p.remove_entry(row)
    assert seen == after
    assert getattr(p.current_entry(), "title", None) == current
    p.deleteLater()
