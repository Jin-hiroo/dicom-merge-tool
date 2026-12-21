"""2D 直交スライス重ね合わせビュー。

自動レジストレーションを使わない方針なので、3D 表面の目視だけでは
mm 精度の追い込みができない。Fixed をグレースケール、Moving を赤で
重ねて表示することで、ズレを桁違いに正確に読めるようにする。
"""
from __future__ import annotations

from contextlib import contextmanager

import numpy as np
from PyQt5 import QtCore, QtGui, QtWidgets

PLANES = [("Axial (横断)", 2), ("Coronal (冠状)", 1), ("Sagittal (矢状)", 0)]
RENDER_SIZE = 420


class SliceCanvas(QtWidgets.QLabel):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setAlignment(QtCore.Qt.AlignCenter)
        self.setMinimumHeight(220)
        self.setStyleSheet("background:#0e0f12; border:1px solid #2a2d35;")
        self.setText("シリーズを選択してください")
        self._pixmap: QtGui.QPixmap | None = None

    def set_image(self, image: QtGui.QImage | None):
        if image is None:
            self._pixmap = None
            self.setText("表示できるスライスがありません")
            return
        self._pixmap = QtGui.QPixmap.fromImage(image)
        self._rescale()

    def resizeEvent(self, event):       # noqa: N802
        super().resizeEvent(event)
        self._rescale()

    def _rescale(self):
        if self._pixmap is not None:
            self.setPixmap(self._pixmap.scaled(self.size(), QtCore.Qt.KeepAspectRatio,
                                               QtCore.Qt.SmoothTransformation))


class Viewer2D(QtWidgets.QWidget):
    """Fixed(グレー) に Moving(赤) を重ねた直交断面。"""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._fixed = None
        self._moving = None
        self._transform = None
        self._threshold = 250.0
        self._bounds = None
        self._overlay_alpha = 0.55
        self._window = (-200.0, 1200.0)     # 骨に合わせた表示ウィンドウ
        self._gray_lut = None
        # (役割, 軸) -> (ボリューム, 条件, 結果)。閾値や濃さだけの変更では再サンプルしない
        self._samples = {}
        self._hold = 0
        self._dirty = False

        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.setSpacing(4)

        self.tabs = QtWidgets.QTabWidget()
        self._canvases = {}
        self._sliders = {}
        for label, axis in PLANES:
            page = QtWidgets.QWidget()
            v = QtWidgets.QVBoxLayout(page)
            v.setContentsMargins(2, 2, 2, 2)
            canvas = SliceCanvas()
            slider = QtWidgets.QSlider(QtCore.Qt.Horizontal)
            slider.setRange(0, 100)
            slider.setValue(50)
            slider.valueChanged.connect(self.refresh)
            v.addWidget(canvas, 1)
            v.addWidget(slider)
            self._canvases[axis] = canvas
            self._sliders[axis] = slider
            self.tabs.addTab(page, label)
        self.tabs.currentChanged.connect(lambda _: self.refresh())
        layout.addWidget(self.tabs, 1)

        row = QtWidgets.QHBoxLayout()
        self.alpha_label = QtWidgets.QLabel("Moving の濃さ")
        row.addWidget(self.alpha_label)
        self.alpha_slider = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.alpha_slider.setRange(0, 100)
        self.alpha_slider.setValue(55)
        self.alpha_slider.setFixedWidth(120)
        self.alpha_slider.valueChanged.connect(self._on_alpha)
        row.addWidget(self.alpha_slider)
        row.addStretch(1)
        self.hint = QtWidgets.QLabel("Fixed = グレー / Moving = 赤")
        self.hint.setStyleSheet("color:#8b93a3;")
        row.addWidget(self.hint)
        layout.addLayout(row)

    # ------------------------------------------------------------------
    def set_volumes(self, fixed, moving, threshold: float):
        self._fixed, self._moving = fixed, moving
        self._threshold = float(threshold)
        self._bounds = self._combined_bounds()
        # 使わなくなったボリュームを掴み続けない
        current = {"fixed": fixed, "moving": moving}
        self._samples = {k: v for k, v in self._samples.items() if v[0] is current[k[0]]}
        # 単体表示のときに「Moving = 赤」と出ていると紛らわしい
        single = moving is None
        self.hint.setText("単体表示" if single else "Fixed = グレー / Moving = 赤")
        self.alpha_slider.setVisible(not single)
        self.alpha_label.setVisible(not single)
        self.refresh()

    def set_transform(self, matrix):
        self._transform = matrix
        self.refresh()

    def set_threshold(self, threshold: float):
        self._threshold = float(threshold)
        self.refresh()

    def clear(self):
        self._fixed = self._moving = self._bounds = None
        self._samples.clear()
        for canvas in self._canvases.values():
            canvas.set_image(None)

    def _on_alpha(self, value):
        self._overlay_alpha = value / 100.0
        self.refresh()

    def _combined_bounds(self):
        boxes = [v.world_bounds(t) for v, t in ((self._fixed, None),
                                                 (self._moving, self._transform))
                 if v is not None]
        if not boxes:
            return None
        return np.stack([np.min([b[0] for b in boxes], axis=0),
                         np.max([b[1] for b in boxes], axis=0)])

    @contextmanager
    def hold_refresh(self):
        """この間の refresh() を、抜けるときの 1 回にまとめる。"""
        self._hold += 1
        try:
            yield
        finally:
            self._hold -= 1
            if not self._hold and self._dirty:
                self._dirty = False
                self.refresh()

    # ------------------------------------------------------------------
    def refresh(self):
        if self._hold:
            self._dirty = True
            return
        if self._fixed is None:
            return
        axis = PLANES[self.tabs.currentIndex()][1]
        bounds = self._combined_bounds()
        if bounds is None:
            return
        self._bounds = bounds

        from app.core import resample
        frac = self._sliders[axis].value() / 100.0
        position = bounds[0][axis] + (bounds[1][axis] - bounds[0][axis]) * frac
        min_u, max_u, min_v, max_v = resample.plane_extent(bounds, axis)
        aspect = (max_v - min_v) / max(max_u - min_u, 1e-6)
        size = (RENDER_SIZE, max(16, min(int(RENDER_SIZE * aspect), 1024)))
        geometry = (axis, position, bounds.tobytes(), size)

        try:
            f_vals, f_mask = self._sample("fixed", self._fixed, geometry, None)
        except Exception:      # noqa: BLE001 - 描画は失敗しても致命的ではない
            return
        gray = self._to_grayscale(f_vals, f_mask)
        rgb = np.dstack([gray, gray, gray])
        if self._moving is not None:
            try:
                m_vals, m_mask = self._sample("moving", self._moving, geometry,
                                              self._transform)
                self._overlay_red(rgb, gray, m_vals, m_mask)
            except Exception:  # noqa: BLE001
                pass
        self._canvases[axis].set_image(self._to_qimage(rgb))

    def _sample(self, role, volume, geometry, transform):
        """resample.sample_plane の結果を、同じ条件なら使い回す。"""
        from app.core import resample
        key = geometry + (None if transform is None
                          else np.asarray(transform, float).tobytes(),)
        cached = self._samples.get((role, geometry[0]))
        if cached is not None and cached[0] is volume and cached[1] == key:
            return cached[2]
        axis, position, _, (width, height) = geometry
        result = resample.sample_plane(volume, axis, position, self._bounds,
                                       width, height, transform)
        # 次の呼び出し側が書き換えても壊れないよう、読み取り専用にして控える
        for arr in result:
            arr.flags.writeable = False
        self._samples[(role, axis)] = (volume, key, result)
        return result

    # ------------------------------------------------------------------
    def _to_grayscale(self, vals, mask) -> np.ndarray:
        lo, hi = self._window
        if vals.dtype != np.int16:
            g = np.clip((vals.astype(np.float32) - lo) / max(hi - lo, 1e-6), 0.0, 1.0)
            g = (g * 255).astype(np.uint8)
        else:
            if self._gray_lut is None or self._gray_lut[0] != self._window:
                # int16 の全値について、表示ウィンドウでの濃さを一度だけ計算しておく
                hu = np.arange(65536, dtype=np.uint16).view(np.int16).astype(np.float32)
                g = np.clip((hu - lo) / max(hi - lo, 1e-6), 0.0, 1.0)
                self._gray_lut = (self._window, (g * 255).astype(np.uint8))
            g = self._gray_lut[1][vals.view(np.uint16)]
        g[~mask] = 0
        return g

    def _overlay_red(self, rgb, gray, vals, mask):
        """閾値以上の Moving を赤く重ねる (rgb を書き換える)。"""
        hit = mask & (vals >= self._threshold)
        if not np.any(hit):
            return
        a = float(self._overlay_alpha)
        level = np.arange(256, dtype=np.float32)
        red = np.clip(level * (1 - a) + 255.0 * a, 0, 255).astype(np.uint8)
        other = np.clip(level * (1 - a), 0, 255).astype(np.uint8)
        g = gray[hit]
        rgb[hit] = np.stack([red[g], other[g], other[g]], axis=-1)

    @staticmethod
    def _to_qimage(rgb: np.ndarray) -> QtGui.QImage:
        # 上下反転して解剖学的な向き (上が頭側/前側) に合わせる
        rgb = np.ascontiguousarray(rgb[::-1])
        h, w, _ = rgb.shape
        img = QtGui.QImage(rgb.data, w, h, 3 * w, QtGui.QImage.Format_RGB888)
        return img.copy()
