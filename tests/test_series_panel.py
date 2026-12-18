"""SeriesPanel の描き直しが、不要なプレビュー再生成を招かないこと。"""
import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
QtWidgets = pytest.importorskip("PyQt5.QtWidgets")


@pytest.fixture(scope="module")
def app():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


@pytest.fixture
def panel(app):
    from app.ui.series_panel import SeriesEntry, SeriesPanel
    p = SeriesPanel()
    p.add_entries([SeriesEntry(title="A"), SeriesEntry(title="B")])
    p.list.setCurrentRow(0)
    seen = []
    p.selection_changed.connect(seen.append)
    yield p, seen
    p.deleteLater()


def test_color_change_does_not_signal_selection(panel):
    p, seen = panel
    changed = []
    p.color_changed.connect(changed.append)
    p._apply_color((1.0, 0.0, 0.0))
    assert changed == [0]
    assert seen == []


def test_plain_refresh_does_not_signal_selection(panel):
    p, seen = panel
    p.refresh()
    p.set_preview_entry(p.entries[0])
    assert seen == []


def test_selection_still_signals_when_entry_changes(panel):
    p, seen = panel
    p.list.setCurrentRow(1)
    assert seen == [1]
    # 選んでいた行が消えたら、選ばれているシリーズが変わるので知らせる
    seen.clear()
    p.remove_entry(1)
    assert seen and seen[-1] == 0


def test_removing_selected_entry_signals_new_selection(panel):
    p, seen = panel
    p.remove_entry(0)              # A を選んだまま A を消すと B が選ばれる
    assert p.current_entry().title == "B"
    assert seen == [0]


def test_removing_last_entry_signals_empty_selection(app):
    from app.ui.series_panel import SeriesEntry, SeriesPanel
    p = SeriesPanel()
    p.add_entries([SeriesEntry(title="A")])
    seen = []
    p.selection_changed.connect(seen.append)
    p.remove_entry(0)
    assert seen == [-1]
    p.deleteLater()
