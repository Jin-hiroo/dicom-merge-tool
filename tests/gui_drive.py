"""GUI をプログラムから操作して一連のワークフローを検証する。

実際のボタン/シグナルを叩き、各段階でスクリーンショットを保存する。
制約1 (UI が固まらない) の確認も兼ねる: 重い処理の最中も
processEvents() が回り続けることを計測する。プレビューモード (選んだ 1 件
だけを表示し、位置合わせと往復しても作業が失われない) もここで確かめる。
使い方: python tests/gui_drive.py [出力フォルダ]
"""
from __future__ import annotations

import os
import sys
import time
from contextlib import contextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np                                            # noqa: E402
import pydicom                                                # noqa: E402
import vtk                                                    # noqa: E402
from PyQt5 import QtWidgets                                   # noqa: E402

from app import config                                        # noqa: E402
from app.core.export_dicom import read_back_volume            # noqa: E402
from app.ui.main_window import (DARK_QSS, MODE_ALIGN,         # noqa: E402
                                MODE_PREVIEW, MainWindow)
from app.ui.series_panel import (PREVIEW_KEY, ROLE_FIXED,     # noqa: E402
                                 ROLE_MOVING, color_for_key)
from tests.make_phantom import build                          # noqa: E402

OUT = Path(sys.argv[1] if len(sys.argv) > 1 else "/tmp/gui_out")
OUT.mkdir(parents=True, exist_ok=True)
# 起動時のセッション復元プロンプトは対象外 (復元がシリーズ一覧を差し替えてしまう)。
# ユーザーの実際の環境設定を自動テストが上書きしないよう別スコープにする
os.environ["HEAD3DV1_NO_RESTORE"] = "1"
os.environ["HEAD3DV1_SETTINGS_SCOPE"] = "test-gui-drive"

APP = None
_ticks = 0


def OK(*_a, **_k):                                            # noqa: N802
    return QtWidgets.QMessageBox.Ok


def pump(seconds=0.05):
    global _ticks
    end = time.time() + seconds
    while time.time() < end:
        APP.processEvents()
        _ticks += 1
        time.sleep(0.002)


def wait_idle(window, label="", timeout=120):
    """処理完了まで待つ。待っている間 UI が応答し続けているかも数える。"""
    global _ticks
    _ticks = 0
    t0 = time.time()
    while window.runner.busy and time.time() - t0 < timeout:
        APP.processEvents()
        _ticks += 1
        time.sleep(0.002)
    pump(0.15)
    if label:
        print(f"    {label}: {time.time() - t0:.2f}s, UI イベントループ {_ticks} 回転"
              f" ({'応答維持' if _ticks > 5 else '★ブロックの疑い'})")


def settle(window, n=4):
    """デバウンスされたプレビュー要求と、それが始めた処理が落ち着くまで待つ。"""
    for _ in range(n):
        wait_idle(window)
        pump(0.05)
    pump(0.2)


@contextmanager
def patched(owner, **funcs):
    """Qt のダイアログ関数を差し替えて、人の操作なしで進める。"""
    saved = {name: getattr(owner, name) for name in funcs}
    for name, func in funcs.items():
        setattr(owner, name, staticmethod(func))
    try:
        yield
    finally:
        for name, func in saved.items():
            setattr(owner, name, func)


def shot(window, name):
    """Qt レイアウトと VTK 描画をそれぞれ保存する。"""
    window.grab().save(str(OUT / f"{name}_layout.png"))
    rw = window.viewer3d.interactor.GetRenderWindow()
    rw.Render()
    grab = vtk.vtkWindowToImageFilter()
    grab.SetInput(rw)
    grab.ReadFrontBufferOff()
    grab.Update()
    writer = vtk.vtkPNGWriter()
    writer.SetFileName(str(OUT / f"{name}_3d.png"))
    writer.SetInputConnection(grab.GetOutputPort())
    writer.Write()
    print(f"    -> {name}_layout.png / {name}_3d.png")


def add_folder(window, folder, label):
    with patched(QtWidgets.QFileDialog, getExistingDirectory=lambda *a, **k: str(folder)):
        window.series_panel.add_btn.click()
        wait_idle(window, f"走査 {label}")


def nudge(window, key, index, count=1):
    """位置合わせの [−] (index 0) / [＋] (index 1) を count 回押す。"""
    btn = window.align_panel.rows[key].findChildren(QtWidgets.QPushButton)[index]
    for _ in range(count):
        btn.click()
        APP.processEvents()


def merge(window, nth=""):
    with patched(QtWidgets.QMessageBox, question=OK):
        window.merge_panel.merge_btn.click()
        wait_idle(window, f"{nth}融合")
        wait_idle(window, f"{nth}結合後プレビュー")


def visible(window, key):
    actor = window.viewer3d._actors.get(key)
    return bool(actor and actor.GetVisibility())


def check_preview_mode(window):
    """プレビューは選んだ 1 件 *だけ* を表示する独立したモード。往復しても作業が残る。"""
    sp, ap, mp = window.series_panel, window.align_panel, window.merge_panel
    align_vals = dict(ap.transform.values())
    align_metric = window.metric.evaluate(ap.transform.matrix())["mean_mm"]
    polys = {k: window._meshes[k]["poly"] for k in (ROLE_FIXED, ROLE_MOVING)}
    align_camera = window.viewer3d.save_camera()
    assert window._mode == MODE_ALIGN, "起動時は位置合わせモードのはず"
    assert visible(window, ROLE_FIXED) and visible(window, ROLE_MOVING)

    window.mode_tabs.setCurrentIndex(1)
    settle(window)
    assert window._mode == MODE_PREVIEW
    assert visible(window, PREVIEW_KEY), "プレビューが表示されていない"
    assert not visible(window, ROLE_FIXED), "★Fixed が見えたままになっている"
    assert not visible(window, ROLE_MOVING), "★Moving が見えたままになっている"
    assert window._preview_entry is sp.current_entry()
    print(f"    表示中: プレビューのみ / 対象: {window._preview_entry.title}")
    shot(window, "02b_preview_mode")
    for key, poly in polys.items():          # メッシュは破棄しない (往復で再生成しない)
        assert window._meshes[key]["poly"] is poly, f"★{key} のメッシュが作り直された"

    before = window._meshes[PREVIEW_KEY]["poly"]
    sp.list.setCurrentRow(0)                 # 選択＝即表示
    settle(window)
    assert window._preview_entry is sp.entries[0], "選択に追従していない"
    assert window._meshes[PREVIEW_KEY]["poly"] is not before, "メッシュが差し替わっていない"

    modals = []                              # 連打してもモーダルは出ない
    with patched(QtWidgets.QMessageBox, information=lambda *a, **k: modals.append(a[1:2])):
        for row in (1, 0, 1, 0, 1):
            sp.list.setCurrentRow(row)
            APP.processEvents()
            time.sleep(0.02)
        settle(window, 8)
    assert not modals, f"★モーダルが出た: {modals}"
    assert window._preview_entry is sp.entries[1], \
        f"最後に選んだものが表示されていない: {window._preview_entry.title}"
    assert visible(window, PREVIEW_KEY)
    print(f"    5 回連続切替後も正常: {window._preview_entry.title} (モーダルなし)")

    assert window._export_target() is window._preview_entry, "★書き出し対象がプレビューと違う"
    assert mp.export_btn.isEnabled() and mp.export_dicom_btn.isEnabled()
    assert not mp.merge_btn.isEnabled(), "★プレビュー中に結合が押せる"
    print(f"    パネル表示: {mp.export_hint.text()} / 結合は無効")

    window.mode_tabs.setCurrentIndex(0)      # 位置合わせへ戻る: 作業も視点も元通り
    settle(window)
    assert window._mode == MODE_ALIGN
    assert visible(window, ROLE_FIXED) and visible(window, ROLE_MOVING), "★戻っても表示されない"
    assert not visible(window, PREVIEW_KEY), "★プレビューが残っている"
    for key, poly in polys.items():
        assert window._meshes[key]["poly"] is poly, "★戻りで再生成された"
    after_vals = dict(ap.transform.values())
    assert after_vals == align_vals, f"★位置合わせが変わった: {align_vals} -> {after_vals}"
    metric = window.metric.evaluate(ap.transform.matrix())["mean_mm"]
    assert abs(metric - align_metric) < 1e-9, "★重なり誤差が変わった"
    cam = window.viewer3d.save_camera()
    assert np.allclose(cam["position"], align_camera["position"], atol=1e-6), \
        "★視点が復元されていない"
    assert window._export_target() is sp.by_role(ROLE_FIXED), "★書き出し対象が Fixed に戻らない"
    assert mp.merge_btn.isEnabled(), "★結合が有効に戻らない"
    print(f"    戻り: 重なり誤差 {metric:.3f} mm と視点は往復前と一致、書き出し対象は Fixed")
    shot(window, "02c_back_to_align")


def main():
    global APP
    print("=== 合成ファントムを生成 ===")
    ph = build(OUT / "phantom")
    print(f"    仕込んだズレ {ph['offset']} / 正解の補正 {ph['correction']}")

    APP = QtWidgets.QApplication(sys.argv[:1])
    APP.setStyleSheet(DARK_QSS)
    window = MainWindow()
    window.show()
    window.viewer3d.initialize()
    pump(0.4)
    sp, ap, mp = window.series_panel, window.align_panel, window.merge_panel

    print("\n=== [1] シリーズ A/B を読み込む ===")
    add_folder(window, ph["folder_a"], "A")
    add_folder(window, ph["folder_b"], "B")
    print(f"    一覧: {[e.title for e in sp.entries]}")
    assert len(sp.entries) == 2, "2 シリーズ検出されていない"
    for row in (0, 1):
        sp.list.setCurrentRow(row)
        sp.load_btn.click()
        wait_idle(window, f"読込 row{row}")
    assert all(e.loaded for e in sp.entries), "読込未完了"

    print("\n=== [2] Fixed / Moving を割り当ててプレビュー生成 ===")
    # 1 本目は読込時に自動で Fixed になる。ボタンは冪等なので押しても変わらない
    sp.list.setCurrentRow(0)
    sp.fixed_btn.click()
    wait_idle(window, "Fixed プレビュー")
    assert sp.entries[0].role == ROLE_FIXED, "Fixed 割当が冪等でない"
    sp.list.setCurrentRow(1)
    sp.moving_btn.click()
    wait_idle(window, "Moving プレビュー")
    pump(0.6)
    assert window.viewer3d.has(ROLE_FIXED), "Fixed が表示されていない"
    assert window.viewer3d.has(ROLE_MOVING), "Moving が表示されていない"
    window.viewer3d.set_view("前 (A)")
    pump(0.3)
    print("    " + ap.metric_label.text().replace("\n", " | "))
    shot(window, "01_misaligned")

    print("\n=== [2b] シリーズごとの表示色を変える ===")
    red = (0.90, 0.38, 0.38)
    sp.list.setCurrentRow(1)
    sp._apply_color(red)
    pump(0.3)
    got = window.viewer3d._actors[ROLE_MOVING].GetProperty().GetColor()
    print(f"    Moving の色: {tuple(round(c, 3) for c in got)}")
    assert np.allclose(got, red, rtol=0, atol=1e-3), f"指定色が 3D に反映されていない: {got}"
    # 色替えでメッシュを作り直さない (位置合わせ中でも巻き戻らない)。役割を跨いでも色は保たれる
    assert not window.runner.busy, "色替えで再メッシュが走っている"
    assert color_for_key(sp.entries[1], ROLE_FIXED) == red
    shot(window, "01b_series_color")
    print("    既定に戻す")
    sp._apply_color(None)
    pump(0.3)
    got = window.viewer3d._actors[ROLE_MOVING].GetProperty().GetColor()
    assert np.allclose(got, config.COLOR_MOVING, rtol=0, atol=1e-3), f"既定色に戻っていない: {got}"

    print("\n=== [3] X/Y/Z・回転ボタンで位置合わせ ===")
    before = window.metric.evaluate(ap.transform.matrix())
    print(f"    調整前: 平均 {before['mean_mm']:.3f} mm")
    # 正解は (-7, +4, -11)。1mm ステップでボタンを連打して追い込む
    t0 = time.time()
    plan = [("tx", 0, 7), ("ty", 1, 4), ("tz", 0, 11)]
    for key, index, count in plan:
        nudge(window, key, index, count)
    clicks = sum(c for _, _, c in plan)
    dt = time.time() - t0
    print(f"    ボタン {clicks} 回クリック: {dt*1000:.0f} ms "
          f"({dt/clicks*1000:.1f} ms/回、メッシュ再構築なし)")
    vals = ap.transform.values()
    print(f"    現在の変換: tx={vals['tx']:.1f} ty={vals['ty']:.1f} tz={vals['tz']:.1f}")
    assert (vals["tx"], vals["ty"], vals["tz"]) == ph["correction"], \
        f"ボタン操作の結果が正解と違う: {vals}"
    after = window.metric.evaluate(ap.transform.matrix())
    print(f"    調整後: 平均 {after['mean_mm']:.3f} mm (重複点 {after['n_overlap']:,})")
    assert after["mean_mm"] < before["mean_mm"], "位置合わせで改善していない"
    pump(0.3)
    shot(window, "02_aligned")

    print("\n=== [4] 回転ボタンの確認 ===")
    nudge(window, "rz", 1, 5)
    assert abs(ap.transform.rz - 5.0) < 1e-6, "回転が効いていない"
    rotated = window.metric.evaluate(ap.transform.matrix())
    print(f"    Yaw +5° 後: 平均 {rotated['mean_mm']:.3f} mm (悪化するはず)")
    assert rotated["mean_mm"] > after["mean_mm"], "回転しても指標が変わらない"
    nudge(window, "rz", 0, 5)
    assert abs(ap.transform.rz) < 1e-6
    print("    回転を戻して復帰: OK")

    print("\n=== [5] Undo / Redo ===")
    nudge(window, "tz", 1)
    moved = ap.transform.tz
    for btn, expected, what in ((ap.undo_btn, ph["correction"][2], "Undo"),
                                (ap.redo_btn, moved, "Redo"), (ap.undo_btn, None, "")):
        btn.click()
        APP.processEvents()
        assert expected is None or abs(ap.transform.tz - expected) < 1e-9, f"{what} 失敗"
    print("    Undo/Redo: OK")

    print("\n=== [6] プレビューモードとの往復 ===")
    check_preview_mode(window)

    print("\n=== [7] 2D 重ね合わせビュー ===")
    for i in range(3):
        window.viewer2d.tabs.setCurrentIndex(i)
        pump(0.25)
    window.viewer2d.tabs.setCurrentIndex(1)   # coronal は継ぎ目が見やすい
    pump(0.3)
    pixmap = window.viewer2d._canvases[1].pixmap()
    assert pixmap is not None and not pixmap.isNull(), "2D スライスが描画されていない"
    pixmap.save(str(OUT / "03_coronal_overlay.png"))
    print("    -> 03_coronal_overlay.png")

    print("\n=== [8] 結合を実行 ===")
    print("    " + mp.grid_label.text().replace("\n", " | "))
    merge(window)
    pump(0.5)
    merged = sp.by_role(ROLE_FIXED)
    assert merged is not None and merged.merged, "結合結果が Fixed になっていない"
    mv = merged.volume
    lo, hi = mv.world_bounds()
    print(f"    結合結果: {mv.name}")
    print(f"      {mv.shape_xyz} ボクセル / z 範囲 {lo[2]:.1f} 〜 {hi[2]:.1f} mm")
    assert abs(lo[2] - 0.0) < 1e-6
    assert abs(hi[2] - 200.0) < 1e-6, "結合後の範囲が正解と違う"
    assert sp.by_role(ROLE_MOVING) is None, "Moving が残っている"
    window.viewer3d.set_view("前 (A)")
    pump(0.4)
    shot(window, "04_merged")

    print("\n=== [9] STL 書き出し ===")
    # ここから先の完了ダイアログは出さずに進める
    QtWidgets.QMessageBox.information = staticmethod(lambda *a, **k: None)
    stl_path = OUT / "merged.stl"
    with patched(QtWidgets.QFileDialog, getSaveFileName=lambda *a, **k: (str(stl_path), "STL")), \
            patched(QtWidgets.QMessageBox, question=OK):
        mp.export_btn.click()
        wait_idle(window, "STL 書出し")
    assert stl_path.exists(), "STL が出力されていない"
    reader = vtk.vtkSTLReader()
    reader.SetFileName(str(stl_path))
    reader.Update()
    poly = reader.GetOutput()
    b = poly.GetBounds()
    print(f"    {stl_path.name}: {stl_path.stat().st_size/1024:.0f} KB / "
          f"{poly.GetNumberOfPolys():,} 三角形")
    print(f"    バウンディングボックス: {b[1]-b[0]:.1f} x {b[3]-b[2]:.1f} x {b[5]-b[4]:.1f} mm")
    assert poly.GetNumberOfPolys() > 1000, "STL の中身が乏しい"
    assert (b[5] - b[4]) > 150, "z 方向の長さが足りない (結合されていない?)"

    print("\n=== [9b] DICOM 書き出し ===")
    dicom_parent = OUT / "dicom"
    dicom_parent.mkdir(parents=True, exist_ok=True)
    with patched(QtWidgets.QFileDialog, getExistingDirectory=lambda *a, **k: str(dicom_parent)), \
            patched(QtWidgets.QMessageBox, question=OK):
        mp.export_dicom_btn.click()
        wait_idle(window, "DICOM 書出し")
    written = sorted(dicom_parent.rglob("*.dcm"))
    assert written, "DICOM が出力されていない"
    folder = written[0].parent
    print(f"    {folder.name}/: {len(written):,} 枚 / "
          f"{sum(f.stat().st_size for f in written)/1024/1024:.1f} MB")
    # 書き出したものを読み戻して、結合結果と一致するか確かめる
    merged_vol = sp.by_role(ROLE_FIXED).volume
    back = read_back_volume(folder, OUT / "readback")
    assert back.shape_zyx == merged_vol.shape_zyx, "読み戻しの形状が違う"
    assert np.allclose(back.origin, merged_vol.origin, atol=1e-6)
    assert np.allclose(back.spacing, merged_vol.spacing, atol=1e-6)
    assert np.array_equal(np.asarray(back.array), np.asarray(merged_vol.array)), \
        "読み戻した HU が一致しない"
    ds = pydicom.dcmread(str(written[0]))
    lo, hi = back.world_bounds()
    print(f"    読み戻し一致: {back.shape_xyz} / HU 完全一致")
    print(f"    ImageType={list(ds.ImageType)} PatientID={ds.PatientID}")
    print(f"    z 範囲 {lo[2]:.1f} 〜 {hi[2]:.1f} mm")

    print("\n=== [10] 3 本目の逐次結合が可能か ===")
    add_folder(window, ph["folder_b"], "B(3本目として再利用)")
    sp.list.setCurrentRow(len(sp.entries) - 1)
    sp.load_btn.click()
    wait_idle(window, "3本目の読込")
    sp.moving_btn.click()
    wait_idle(window, "3本目のプレビュー")
    assert sp.by_role(ROLE_FIXED).merged, "結合結果が Fixed のまま残っていない"
    assert sp.by_role(ROLE_MOVING) is not None
    print("    結合済み(Fixed) + 新シリーズ(Moving) の構成を確認: OK")
    merge(window, "2 回目の")                # A+B に C を足せること
    second = sp.by_role(ROLE_FIXED)
    assert second is not None and second.merged
    print(f"    2 回目の結合結果: {second.volume.name}")
    assert "3 シリーズ" in second.volume.name, f"世代表記が期待と違う: {second.volume.name}"
    assert len(second.volume.name) < 40, "名前が伸び続けている"
    shot(window, "05_third_series")

    print("\n" + "=" * 62)
    print("すべての GUI ワークフロー検証をパスしました")
    print("=" * 62)
    window.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
