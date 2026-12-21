# up-ui: app/ui の最適化 (作業メモ)

ブランチ: `perf/optimise-ui` (02cad6c から)。Python のみ、Rust なし。
ベンチ: `bench/bench_ui.py` (`BENCH_ROOT=<別の木>` で同じスクリプトのまま別のコードを測れる)。

## 状態 (完了)
- [x] ベンチとベースライン (`up-ui-baseline.json`、作業前に測ったもの)
- [x] 3D 描画と 2D 再描画のまとめ (hold_render / hold_refresh)、2D 断面のキャッシュ、遅延 import
- [x] preview_mode_drive を gui_drive に統合、smoke / test_series_panel を圧縮
- [x] パネルと main_window の圧縮
- [x] Codex レビュー (4 件を修正、再レビューは指摘なし)
- [x] 最終ベンチ (`up-ui-baseline-rerun.json` と `up-ui-after.json`)

## 速度 (5 回の最良、ベースと新コードを続けて同じ負荷で測定)
起動は 8 回ずつ交互に測った最良値 (中央値は下に併記)。単位 ms。

| 経路 | 元 | 新 | 変化 | 描画回数 / 断面サンプル (元 -> 新) |
|---|---:|---:|---:|---|
| 起動 合計 | 3644 | 2350 | -35% | 中央値 5022 -> 2690 (-46%) |
| 起動 import | 2103 | 725 | -66% | 中央値 3220 -> 882 (-73%) |
| nudge (1 回) | 273 | 279 | 差なし | render 1 -> 1, sample 2 -> 2 |
| 断面スライダー | 61.5 | 29.7 | -52% | sample 2 -> 2 |
| HU 閾値 | 43.0 | 6.5 | -85% | sample 2 -> 0 |
| 重ね合わせ透明度 | 34.4 | 5.7 | -84% | sample 2 -> 0 |
| Moving 不透明度 | 3.3 | 3.1 | -5% | render 1 -> 1 |
| シリーズ色変更 | 16.4 | 17.5 | 差なし | render 1 -> 1 |
| 一覧の描き直し | 13.4 | 7.2 | -47% | |
| busy 切替 | 25.4 | 13.8 | -46% | paint 84 -> 84 |
| クリップスライダー | 6.3 | 3.1 | -50% | render 1 -> 1 |
| モード往復 | 476 | 61 | -87% | render 8 -> 2, sample 4 -> 0, paint 175 -> 145 |
| メッシュ到着 | 553 | 280 | -49% | render 5 -> 1, sample 6 -> 1 |

50% に届かない経路とその理由:
- nudge: 約 85% が `SurfaceMetric.evaluate` (app/core/metrics.py の cKDTree 問い合わせ)。
  2D の再描画は残りの多くが `resample.sample_plane` (app/core/resample.py)。どちらも
  up-core の範囲。UI 側の描画は 1 回、断面は 2 枚で、元から最小。
- メッシュ到着: 1 回あたり約 300 ms のうち `evaluate` が約 195 ms、`SurfaceMetric` の
  作成が約 27 ms (どちらも app/core)。UI 側は描画 5 -> 1 回、断面 6 -> 1 枚に減らした。
- 起動 合計: import は 66% 減ったが、MainWindow の構築 (約 780 ms) と表示 (約 450 ms) は
  Qt のウィジェット生成 (addWidget、最初のスタイル適用) と VTK の描画ウィンドウ作成で、
  元と同じ。減らすにはウィジェットの組み方を変える必要があり、見た目が変わりうるので
  手を付けていない。
- Moving 不透明度、色変更、クリップ: VTK の Render 1 回がほぼ全部で、回数は元から 1 回。
  数 ms の経路なので負荷による揺れが大きい。
- 一覧の描き直し、busy 切替: 揺れの範囲で 46-47%。一覧はラッパーの series_view が
  独自のデリゲートで描くため、clear して作り直す方式を変えていない (Mac で確かめられない)。

ベンチの `mesh_arrival` は最初、同じ面のオブジェクトを渡し直していた。実際の作業スレッドは
毎回新しい面と縮小ボリュームを返すので、2 組を交互に渡す形に直してから測り直した
(元コードにはどちらの場合も使い回しがないので、元の数字の意味は変わらない)。

## 主な変更
- viewer3d: `hold_render()` で入れ子の描画要求を 1 回にまとめる。vtkmodules から必要な
  ものだけ import。`set_transform` などを `_update` にまとめた。
- viewer2d: `hold_refresh()`、役割と軸ごとの断面キャッシュ (ボリュームの同一性、位置、
  範囲、大きさ、変換行列が鍵。配列は読み取り専用)。int16 のグレー変換は窓ごとの LUT
  (その他の型は元の浮動小数の計算)、赤の重ね合わせはその場で書き込む。162 通りで
  元と画素が一致することを確かめた。
- main_window: `_batched` で、モード切替、プレビュー確定、色変更、再生成、メッシュ到着の
  描画と再描画を 1 回にまとめる。`SurfaceMetric` を同じ 2 つの面なら使い回し、同じ行列の
  評価は覚えておく (面を捨てた、差し替えた、セッションを復元したときは手放す)。
  metrics / resample / export_dicom / workers.tasks は使うときに import。
- パネル: 同じ形のウィジェット作りをループと小さな関数にまとめた。文言、名前、シグナル、
  ラッパーが使う属性 (`_section`、`_syncing` など) はそのまま。

## 行数 (wc -l、範囲: app/ui/*.py と tests の 4 ファイル)
| | 元 | 新 | 変化 |
|---|---:|---:|---:|
| 全行 | 3443 | 3124 | -9.3% |
| 空行を除く | 2976 | 2755 | -7.4% |

元には tests/preview_mode_drive.py (145 行) を含む (gui_drive に統合して削除)。
新しいベンチ `bench/bench_ui.py` は道具なので数えていない。
目標の 30% には届かない。コメントと空行を全部消しても約 2550 行 (-26%) で、それ以上は
機能を削るか読めないコードにするしかない。説明のコメントは残した。

## テスト (すべて最新のコードで)
- upstream: `python -m pytest -q` で 79 passed (元 80。series_panel の 5 件を 4 件に
  まとめた。確かめる内容は同じ)。
- ラッパー (worktree 直下): 260 passed、2 failed。落ちる 2 件は test_updater の
  test_install_problem と test_schedule_swap_waits_for_exit_then_replaces で、macOS の
  シェルツールが要るため元のコードでも Windows では落ちる。
- `tests/gui_drive.py`: 通過。`tests/smoke_qt_vtk.py --capture`: 通過。
- ラッパーが使う upstream の名前: 欠けなし (名前の一覧を元と比べた)。
- 文言: UI に出る文字列は元と同じ (差は内部の属性名とフォーマット指定の断片だけ)。

走らせ方の注意:
- Windows では QT_QPA_PLATFORM=offscreen だと VTK が access violation で落ちる。
  環境変数なし (windows platform) で走らせる。test_series_panel は VTK を使わないので
  自分で offscreen にしている。
- gui_drive は日本語を出力するので `PYTHONIOENCODING=utf-8` を付ける。

## 残る問題
- プレビューの連打 (gui_drive の [2] の 5 回切替): 200 ms のデバウンスの途中で処理が
  始まると、最後の選択を取りこぼすことがある。元のコードにある競合で、CPU 負荷が高いと
  元でも新でも起こりうる (新で 5 回中 2 回、元で 3 回中 0 回。手順ごとの時間は新の方が
  同じか短い)。直すと動きが変わるので触っていない。
- 既存の UI 文言の中の em dash は、文言を変えない決まりのため残した。コメント、
  テストの出力、smoke のウィンドウ題名からは外した。
- smoke の題名は "head3Dv1 smoke test: Qt + VTK" に変わった (テスト用の窓だけ)。
  gui_drive のスクリーンショットは、旧 preview_mode_drive の 3 枚の代わりに
  02b_preview_mode と 02c_back_to_align を同じ出力先に保存する。
