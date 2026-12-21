"""UI のホットパスのベンチマーク (app/ui)。

使い方: python bench/bench_ui.py [--json OUT] [--rounds 5]
各操作を rounds 回くり返し、1 回あたりの最良の平均時間と、1 操作あたりの
VTK 描画 (Render) 回数・2D 断面の再サンプル回数・Qt の再描画 (Paint) 回数を出す。
Windows では QT_QPA_PLATFORM=offscreen だと VTK が落ちるので、既定の platform で動かす。
ユーザーの設定やセッションには触れない (close() を呼ばない)。
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(os.environ.get("BENCH_ROOT") or Path(__file__).resolve().parent.parent)
sys.path.insert(0, str(ROOT))
os.environ["HEAD3DV1_NO_RESTORE"] = "1"
os.environ["HEAD3DV1_SETTINGS_SCOPE"] = "bench-ui"

STARTUP = r"""
import os, sys, time
t0 = time.perf_counter()
from PyQt5 import QtCore, QtWidgets
QtCore.QCoreApplication.setAttribute(QtCore.Qt.AA_ShareOpenGLContexts, True)
app = QtWidgets.QApplication(sys.argv[:1])
t1 = time.perf_counter()
from app.ui.main_window import DARK_QSS, MainWindow
app.setStyleSheet(DARK_QSS)
t2 = time.perf_counter()
w = MainWindow()
t3 = time.perf_counter()
w.show(); w.viewer3d.initialize(); app.processEvents()
t4 = time.perf_counter()
print(t2 - t1, t3 - t2, t4 - t3, t4 - t0)
w.runner.shutdown(); w.viewer3d.close_viewer(); w.hide()
"""


def bench_startup(rounds):
    env = dict(os.environ, PYTHONPATH=str(ROOT))
    runs = []
    for _ in range(rounds):
        out = subprocess.run([sys.executable, "-c", STARTUP], cwd=ROOT, env=env,
                             capture_output=True, text=True, check=True).stdout
        runs.append([float(v) for v in out.split()[-4:]])
    best = min(runs, key=lambda r: r[3])
    return {"import_ms": best[0] * 1e3, "construct_ms": best[1] * 1e3,
            "show_ms": best[2] * 1e3, "total_ms": best[3] * 1e3}


def make_volume(z0, offset=(0.0, 0.0, 0.0), dims=(256, 256, 300),
                spacing=(0.4, 0.4, 0.5)):
    """プレビュー用ボリューム相当 (512x512x600 を 1/2 に縮めた大きさ)。"""
    import numpy as np

    from app.core.volume import Volume
    from tests.make_phantom import phantom_hu
    nx, ny, nz = dims
    xs = (np.arange(nx) - nx / 2) * spacing[0]
    ys = (np.arange(ny) - ny / 2) * spacing[1]
    zs = z0 + np.arange(nz) * spacing[2]
    zz, yy, xx = np.meshgrid(zs, ys, xs, indexing="ij")
    origin = tuple(float(v + o) for v, o in zip((xs[0], ys[0], zs[0]), offset))
    return Volume(array=phantom_hu(xx, yy, zz), spacing=spacing, origin=origin,
                  direction=np.eye(3), name=f"bench z{z0}")


def sphere(center, res=700):
    import vtk
    s = vtk.vtkSphereSource()
    s.SetCenter(*center)
    s.SetRadius(60.0)
    s.SetThetaResolution(res)
    s.SetPhiResolution(res)
    s.Update()
    return s.GetOutput()


class Counters:
    def __init__(self, app, window):
        from PyQt5 import QtCore

        from app.core import resample
        self.renders = self.samples = self.paints = 0
        window.viewer3d.interactor.GetRenderWindow().AddObserver(
            "StartEvent", lambda *_: self._inc("renders"))
        original = resample.sample_plane

        def counted(*a, **k):
            self.samples += 1
            return original(*a, **k)
        resample.sample_plane = counted

        counters = self

        class PaintFilter(QtCore.QObject):
            def eventFilter(self, obj, event):          # noqa: N802
                if event.type() == QtCore.QEvent.Paint:
                    counters.paints += 1
                return False
        self._filter = PaintFilter()
        app.installEventFilter(self._filter)

    def _inc(self, name):
        setattr(self, name, getattr(self, name) + 1)

    def snapshot(self):
        return (self.renders, self.samples, self.paints)


def setup_window(app):
    import numpy as np

    from app.ui.main_window import DARK_QSS, MainWindow
    from app.ui.series_panel import PREVIEW_KEY, ROLE_FIXED, ROLE_MOVING, SeriesEntry
    app.setStyleSheet(DARK_QSS)
    w = MainWindow()
    w.show()
    w.viewer3d.initialize()
    app.processEvents()

    fixed_vol = make_volume(-10.0)
    moving_vol = make_volume(60.0, offset=(3.0, -2.0, 4.0))
    entries = [SeriesEntry(title="Fixed", volume=fixed_vol, role=ROLE_FIXED),
               SeriesEntry(title="Moving", volume=moving_vol, role=ROLE_MOVING)]
    entries += [SeriesEntry(title=f"Extra {i}", volume=None) for i in range(18)]
    w.series_panel.add_entries(entries)
    w.series_panel.list.setCurrentRow(0)
    params = w._mesh_params()
    polys = {ROLE_FIXED: sphere((0, 0, 60)), ROLE_MOVING: sphere((3, -2, 120))}
    w._mesh_queue = []
    for key, vol in ((ROLE_FIXED, fixed_vol), (ROLE_MOVING, moving_vol)):
        w._on_mesh_done({"role": key, "poly": polys[key], "volume": vol,
                         "preview_volume": vol, "factor": 2, "source": vol,
                         "params": params})
    # プレビュー用の面も用意しておき、モードの往復でメッシュ化が走らないようにする
    w._meshes[PREVIEW_KEY] = {"role": PREVIEW_KEY, "poly": polys[ROLE_FIXED],
                              "volume": fixed_vol, "preview_volume": fixed_vol,
                              "factor": 2, "source": fixed_vol, "params": params}
    w.viewer3d.set_surface(PREVIEW_KEY, polys[ROLE_FIXED])
    w.viewer3d.set_visible(PREVIEW_KEY, False)
    app.processEvents()
    assert w.metric is not None and w.metric.ready
    assert np.asarray(w.viewer2d._fixed.array).shape == (300, 256, 256)
    return w, polys


def measure(app, counters, action, n, rounds):
    best = None
    counts = None
    for r in range(rounds):
        app.processEvents()
        c0 = counters.snapshot()
        t0 = time.perf_counter()
        for i in range(n):
            action(r * n + i)
            app.processEvents()
        dt = (time.perf_counter() - t0) / n
        c1 = counters.snapshot()
        if best is None or dt < best:
            best = dt
        counts = [(b - a) / n for a, b in zip(c0, c1)]
    return {"ms": best * 1e3, "renders": counts[0], "samples": counts[1],
            "paints": counts[2]}


def bench_actions(rounds):
    from PyQt5 import QtCore, QtWidgets
    QtCore.QCoreApplication.setAttribute(QtCore.Qt.AA_ShareOpenGLContexts, True)
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv[:1])
    w, polys = setup_window(app)
    counters = Counters(app, w)
    from app.ui.series_panel import ROLE_MOVING
    sp, seg, v2 = w.series_panel, w.segment_panel, w.viewer2d
    results = {}

    def nudge(i):
        w.align_panel._on_nudge("tx", 1.0 if i % 2 == 0 else -1.0)
    results["nudge"] = measure(app, counters, nudge, 10, rounds)

    def slice_slider(i):
        v2._sliders[2].setValue(20 + (i * 7) % 60)
    results["slice_slider"] = measure(app, counters, slice_slider, 10, rounds)

    def threshold(i):
        seg.slider.setValue(200 + (i * 13) % 200)
    results["threshold"] = measure(app, counters, threshold, 10, rounds)

    def alpha(i):
        v2.alpha_slider.setValue(30 + (i * 11) % 60)
    results["overlay_alpha"] = measure(app, counters, alpha, 10, rounds)

    def opacity(i):
        w.moving_opacity.setValue(20 + (i * 9) % 70)
    results["moving_opacity"] = measure(app, counters, opacity, 10, rounds)

    def color(i):
        sp.list.setCurrentRow(1)
        sp._apply_color((0.9, 0.38, 0.38) if i % 2 == 0 else (0.45, 0.82, 0.48))
    results["series_color"] = measure(app, counters, color, 6, rounds)

    def panel_refresh(i):
        sp.refresh()
    results["series_refresh"] = measure(app, counters, panel_refresh, 10, rounds)

    def busy_cycle(i):
        w.on_busy_changed(True)
        w.on_busy_changed(False)
    results["busy_cycle"] = measure(app, counters, busy_cycle, 6, rounds)

    w.clip_check.setChecked(True)

    def clip(i):
        w.clip_slider.setValue(30 + (i * 7) % 40)
    results["clip_slider"] = measure(app, counters, clip, 10, rounds)
    w.clip_check.setChecked(False)

    def mode_round_trip(i):
        w.mode_tabs.setCurrentIndex(1)
        app.processEvents()
        w.mode_tabs.setCurrentIndex(0)
    results["mode_round_trip"] = measure(app, counters, mode_round_trip, 3, rounds)

    # 作業スレッドの結果と同じく、届くたびに別の面と縮小ボリュームになるよう 2 組を交互に渡す
    m = w._meshes[ROLE_MOVING]
    fresh = []
    for _ in range(2):
        poly = type(m["poly"])()
        poly.DeepCopy(m["poly"])
        fresh.append(dict(m, poly=poly, preview_volume=copy.copy(m["preview_volume"])))

    def mesh_arrival(i):
        w._mesh_queue = []
        w._on_mesh_done(dict(fresh[i % 2]))
    results["mesh_arrival"] = measure(app, counters, mesh_arrival, 3, rounds)

    w.runner.shutdown()
    w.viewer3d.close_viewer()
    w.hide()
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json")
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--skip-startup", action="store_true")
    args = ap.parse_args()
    results = {}
    if not args.skip_startup:
        results["startup"] = bench_startup(args.rounds)
    results.update(bench_actions(args.rounds))
    for name, r in results.items():
        print(f"{name:18s} " + "  ".join(f"{k}={v:8.2f}" for k, v in r.items()))
    if args.json:
        Path(args.json).write_text(json.dumps(results, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
