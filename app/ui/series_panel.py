"""シリーズ一覧パネル。読み込んだシリーズと結合済み結果をまとめて扱う。"""
from __future__ import annotations

from dataclasses import dataclass, field

from PyQt5 import QtCore, QtGui, QtWidgets

from app import config
from app.core.memory import human

ROLE_NONE, ROLE_FIXED, ROLE_MOVING = "", "fixed", "moving"
# 役割とは別枠。Fixed/Moving を割り当てずに単体で 3D 確認するための表示。
PREVIEW_KEY = "preview"

# 色を指定していないシリーズが、表示スロットごとに使う既定色。
DEFAULT_COLORS = {
    ROLE_FIXED: config.COLOR_FIXED,
    ROLE_MOVING: config.COLOR_MOVING,
    PREVIEW_KEY: config.COLOR_PREVIEW,
}


def display_key(entry, preview_entry=None) -> str:
    """その行が今どの表示スロットで出ているか。どこにも出ていなければ ""。

    プレビューは独立したモードになり「どの行を見ているか」はパネル側が持つので、
    entry 単体では判定できない。現在プレビュー中の行を渡してもらう。
    """
    if entry is None:
        return ""
    # プレビュー対象を役割より優先する。プレビューモードでは役割の有無に関わらず
    # プレビュースロットで描画されるため。位置合わせモードでは preview_entry が
    # None になるので、そのときは役割に落ちる。
    if preview_entry is not None and entry is preview_entry:
        return PREVIEW_KEY
    return entry.role or ""


def color_for_key(entry, key: str) -> tuple:
    """表示キーに使う色。シリーズに指定色があればそれを優先する。

    未指定なら役割ごとの既定色に落ちる。どのスロットにも出ていない行は
    「表示したときに役割の色になる」という意味でニュートラルな灰を返す。
    """
    if entry is not None and entry.color:
        return tuple(entry.color)
    return DEFAULT_COLORS.get(key, config.COLOR_MERGED)


def normalize_color(value) -> tuple | None:
    """セッション JSON 由来の色を (r,g,b) float へ正規化する。

    手で編集されたマニフェストでも落ちないよう、壊れていれば None
    (= 既定色) として扱う。
    """
    if value is None:
        return None
    try:
        rgb = [float(v) for v in value]
    except (TypeError, ValueError):
        return None
    if len(rgb) != 3:
        return None
    return tuple(min(max(c, 0.0), 1.0) for c in rgb)


def color_icon(color, size: int = 12) -> QtGui.QIcon:
    """色見本のアイコン。DARK_QSS の影響を受けないよう描画で作る。"""
    pix = QtGui.QPixmap(size, size)
    pix.fill(QtGui.QColor.fromRgbF(*color))
    painter = QtGui.QPainter(pix)
    painter.setPen(QtGui.QColor("#0d0f13"))
    painter.drawRect(0, 0, size - 1, size - 1)
    painter.end()
    return QtGui.QIcon(pix)


@dataclass
class SeriesEntry:
    """一覧の 1 行。DICOM 由来でも結合結果でも同じ形で扱う。"""
    title: str
    info: object = None          # SeriesInfo (DICOM 由来のみ)
    volume: object = None        # Volume (読込済みなら)
    merged: bool = False
    role: str = ROLE_NONE
    # 3D の表示色 (r,g,b) 0.0-1.0。None なら表示スロットごとの既定色を使う。
    color: tuple | None = None
    meta: dict = field(default_factory=dict)
    # セッション復元用: 元 DICOM の在り処 ({"folder":…, "series_uid":…})。
    # 元シリーズは数 GB になりうるのでセッションには実体を持たず、ここから読み直す。
    dicom_ref: dict | None = None

    @property
    def loaded(self) -> bool:
        return self.volume is not None

    def detail(self) -> str:
        if self.volume is not None:
            v = self.volume
            nx, ny, nz = v.shape_xyz
            sx, sy, sz = v.spacing
            return (f"{nx} x {ny} x {nz} ボクセル\n"
                    f"{sx:.3f} x {sy:.3f} x {sz:.3f} mm\n"
                    f"メモリ {human(v.nbytes)}")
        if self.info is not None:
            i = self.info
            return (f"{i.cols} x {i.rows} x {i.n_slices} スライス\n"
                    f"{i.pixel_spacing[1]:.3f} x {i.pixel_spacing[0]:.3f} x "
                    f"{i.slice_spacing:.3f} mm\n"
                    f"推定 {human(i.nbytes)}  (未読込)")
        return ""


_UNSET = object()


class SeriesPanel(QtWidgets.QGroupBox):
    add_folder_requested = QtCore.pyqtSignal()
    load_requested = QtCore.pyqtSignal(int)         # entry index
    roles_changed = QtCore.pyqtSignal()
    remove_requested = QtCore.pyqtSignal(int)
    selection_changed = QtCore.pyqtSignal(int)      # 選択行が変わった (プレビュー用)
    color_changed = QtCore.pyqtSignal(int)          # entry index (表示色のみ変更)

    def __init__(self, parent=None):
        super().__init__("シリーズ", parent)
        self.entries: list[SeriesEntry] = []
        self._preview_entry = None   # プレビューモードで表示中の行
        self._refreshing = False     # refresh() の中で行を選び直している間
        # 一覧を変えたあとの refresh() で「選択が変わったか」を比べる相手。
        # 行を抜いたあとでは currentRow が別のシリーズを指すので、抜く前に控える。
        self._selected_before = _UNSET

        layout = QtWidgets.QVBoxLayout(self)
        layout.setSpacing(6)

        self.add_btn = QtWidgets.QPushButton("DICOM フォルダを追加…")
        self.add_btn.clicked.connect(self.add_folder_requested)
        layout.addWidget(self.add_btn)

        self.list = QtWidgets.QListWidget()
        self.list.setAlternatingRowColors(True)
        # 結合を重ねると名前が伸びるので、横スクロールバーを出さず省略表示にする
        self.list.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)
        self.list.setTextElideMode(QtCore.Qt.ElideMiddle)
        self.list.setWordWrap(False)
        self.list.setIconSize(QtCore.QSize(12, 12))
        self.list.currentRowChanged.connect(self._on_selection)
        layout.addWidget(self.list, 1)

        self.detail = QtWidgets.QLabel("—")
        self.detail.setWordWrap(True)
        self.detail.setStyleSheet(
            "background:#1a1d24; border:1px solid #2a2d35; border-radius:4px;"
            "padding:6px; color:#c8cedb; font-size:11px;")
        self.detail.setMinimumHeight(74)
        layout.addWidget(self.detail)

        self.load_btn = QtWidgets.QPushButton("読み込む")
        self.load_btn.clicked.connect(
            lambda: self.load_requested.emit(self.list.currentRow()))
        layout.addWidget(self.load_btn)

        self.color_btn = QtWidgets.QPushButton("表示色…")
        self.color_btn.setToolTip(
            "選択中のシリーズを 3D で表示するときの色を決める。\n"
            "Fixed / Moving / プレビューのどれで表示されても、この色が使われる。")
        self.color_btn.clicked.connect(self._choose_color)
        layout.addWidget(self.color_btn)


        role_row = QtWidgets.QHBoxLayout()
        self.fixed_btn = QtWidgets.QPushButton("Fixed に設定")
        self.moving_btn = QtWidgets.QPushButton("Moving に設定")
        self.fixed_btn.clicked.connect(lambda: self._assign(ROLE_FIXED))
        self.moving_btn.clicked.connect(lambda: self._assign(ROLE_MOVING))
        role_row.addWidget(self.fixed_btn)
        role_row.addWidget(self.moving_btn)
        layout.addLayout(role_row)

        self.clear_role_btn = QtWidgets.QPushButton("役割を解除")
        self.clear_role_btn.clicked.connect(self._clear_role)
        layout.addWidget(self.clear_role_btn)

        self.remove_btn = QtWidgets.QPushButton("一覧から削除")
        self.remove_btn.clicked.connect(
            lambda: self.remove_requested.emit(self.list.currentRow()))
        layout.addWidget(self.remove_btn)

        self._refresh_buttons()

    # ------------------------------------------------------------------
    def add_entries(self, entries):
        for e in entries:
            self.entries.append(e)
        self.refresh()
        if self.entries:
            self.list.setCurrentRow(len(self.entries) - 1)

    def remove_entry(self, index: int):
        if 0 <= index < len(self.entries):
            self._selected_before = self.current_entry()
            self.entries.pop(index)
            self.refresh()

    def entry(self, index: int) -> SeriesEntry | None:
        if 0 <= index < len(self.entries):
            return self.entries[index]
        return None

    def current_entry(self) -> SeriesEntry | None:
        return self.entry(self.list.currentRow())

    def by_role(self, role: str) -> SeriesEntry | None:
        for e in self.entries:
            if e.role == role:
                return e
        return None

    def display_key(self, entry) -> str:
        """その行が今どの表示スロットで出ているか (プレビュー対象を加味する)。"""
        return display_key(entry, self._preview_entry)

    def set_preview_entry(self, entry):
        """プレビューモードで表示中の行。色見本の解決に使う。"""
        if entry is self._preview_entry:
            return
        self._preview_entry = entry
        self.refresh()

    def refresh(self):
        row = self.list.currentRow()
        before = self._selected_before
        self._selected_before = _UNSET
        if before is _UNSET:
            before = self.current_entry()
        self._refreshing = True
        try:
            self._rebuild_list(row)
        finally:
            self._refreshing = False
        # 色や役割を変えただけの描き直しでは選択は変わっていない。そこで
        # selection_changed を出すと、プレビュー中は同じシリーズのメッシュ化
        # (不要領域の除去を含む重い処理) がもう一度走ってしまう。
        # 選ばれているシリーズが本当に変わったときだけ知らせる。
        current = self.list.currentRow()
        if self.entry(current) is before:
            self._update_selection_info(current)
        else:
            self._on_selection(current)

    def _rebuild_list(self, row: int):
        self.list.blockSignals(True)
        self.list.clear()
        for e in self.entries:
            tag = {ROLE_FIXED: "  [Fixed]", ROLE_MOVING: "  [Moving]"}.get(e.role, "")
            mark = "●" if e.loaded else "○"
            prefix = "⧉ " if e.merged else ""
            item = QtWidgets.QListWidgetItem(f"{mark} {prefix}{e.title}{tag}")
            item.setIcon(color_icon(color_for_key(e, self.display_key(e))))
            item.setToolTip(f"{e.title}\n{e.detail()}")
            self.list.addItem(item)
        self.list.blockSignals(False)
        if 0 <= row < self.list.count():
            self.list.setCurrentRow(row)
        elif self.list.count():
            self.list.setCurrentRow(0)

    # ------------------------------------------------------------------
    def _assign(self, role: str):
        entry = self.current_entry()
        if entry is None or not entry.loaded:
            return
        if entry.role == role:
            return          # 冪等: 既にその役割ならなにもしない (解除は専用ボタン)
        for e in self.entries:
            if e is not entry and e.role == role:
                e.role = ROLE_NONE
        entry.role = role
        self.refresh()
        self.roles_changed.emit()

    def _clear_role(self):
        entry = self.current_entry()
        if entry is None or not entry.role:
            return
        entry.role = ROLE_NONE
        self.refresh()
        self.roles_changed.emit()

    def _choose_color(self):
        """パレットから選ぶ。末尾から任意色 / 既定へのリセットもできる。"""
        entry = self.current_entry()
        if entry is None:
            return
        current = color_for_key(entry, self.display_key(entry))

        menu = QtWidgets.QMenu(self)
        for name, rgb in config.SERIES_COLOR_PRESETS:
            act = menu.addAction(color_icon(rgb, 14), name)
            act.setData(tuple(rgb))
        menu.addSeparator()
        custom_act = menu.addAction("その他の色…")
        reset_act = menu.addAction("既定に戻す")
        reset_act.setEnabled(entry.color is not None)

        chosen = menu.exec_(self.color_btn.mapToGlobal(
            QtCore.QPoint(0, self.color_btn.height())))
        if chosen is None:
            return
        if chosen is reset_act:
            self._apply_color(None)
        elif chosen is custom_act:
            c = QtWidgets.QColorDialog.getColor(
                QtGui.QColor.fromRgbF(*current), self, "表示色を選択")
            if c.isValid():
                self._apply_color((c.redF(), c.greenF(), c.blueF()))
        else:
            self._apply_color(chosen.data())

    def _apply_color(self, color):
        """選んだ色をシリーズへ反映する。メッシュは作り直さない。"""
        row = self.list.currentRow()
        entry = self.entry(row)
        if entry is None or entry.color == color:
            return
        entry.color = color
        self.refresh()
        self.color_changed.emit(row)

    def _on_selection(self, row: int):
        self._update_selection_info(row)
        if self._refreshing:
            return      # refresh() が最後に、変わったときだけ知らせる
        self.selection_changed.emit(row)

    def _update_selection_info(self, row: int):
        entry = self.entry(row)
        self.detail.setText(entry.detail() if entry else "—")
        self._refresh_buttons()

    def set_mode(self, preview_mode: bool):
        """プレビューモードでは役割の割り当ては使わないので畳む。"""
        for w in (self.fixed_btn, self.moving_btn, self.clear_role_btn):
            w.setVisible(not preview_mode)
        self._refresh_buttons()

    def _refresh_buttons(self):
        entry = self.current_entry()
        has = entry is not None
        loaded = bool(entry and entry.loaded)
        self.load_btn.setEnabled(has and not loaded and entry.info is not None)
        self.fixed_btn.setEnabled(loaded)
        self.moving_btn.setEnabled(loaded)
        self.remove_btn.setEnabled(has)
        self.clear_role_btn.setEnabled(bool(entry and entry.role))
        # 色は未読込でも先に決めておける (表示したときに効く)
        self.color_btn.setEnabled(has)
        self.color_btn.setIcon(
            color_icon(color_for_key(entry, self.display_key(entry)), 14)
            if has else QtGui.QIcon())
        if loaded:
            self.load_btn.setText("読み込み済み")
        else:
            self.load_btn.setText("読み込む")
