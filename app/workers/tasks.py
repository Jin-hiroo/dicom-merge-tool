"""具体的なワーカー群。いずれも Worker を継承し、キャンセルと進捗に対応する。"""
from __future__ import annotations

from pathlib import Path

from app.core import dicom_io, meshing, resample, segment, session
from app.core.export_dicom import export_volume_to_dicom
from app.core.export_stl import export_volume_to_stl
from app.core.metrics import dice_score
from app.workers.base import FunctionWorker, Worker


class ScanWorker(FunctionWorker):
    """フォルダを走査してシリーズ一覧を作る (ピクセルは読まない)。"""

    def __init__(self, folder):
        super().__init__(dicom_io.scan_folder, folder)


class LoadWorker(FunctionWorker):
    """シリーズを HU memmap として読み込む。"""

    def __init__(self, info, scratch_dir=None):
        super().__init__(dicom_io.load_series, info, scratch_dir)


class MeshWorker(Worker):
    """プレビュー用サーフェスを作る (必要なら先に連結成分クリーニング)。

    結果は dict で返し、UI 側が actor に繋ぐ。
    """

    def __init__(self, role: str, volume, threshold: float,
                 largest_component: bool = False, min_island_voxels: int = 0,
                 scratch_dir=None):
        super().__init__()
        self.role, self.volume, self.scratch_dir = role, volume, scratch_dir
        self.params = self.params_of(threshold, largest_component, min_island_voxels)

    @staticmethod
    def params_of(threshold, largest_component, min_island_voxels) -> tuple:
        """メッシュの形を決める条件。同じ入力と同じ条件なら結果も同じになる。"""
        return (float(threshold), bool(largest_component), int(min_island_voxels))

    def run_task(self):
        threshold, largest, islands = self.params
        vol, base, scale = self.volume, 0, 1.0
        if segment.needs_mask(largest, islands):
            vol = segment.clean_volume(
                vol, threshold, largest_component=largest, min_island_voxels=islands,
                scratch_dir=self.scratch_dir,
                progress_cb=lambda p, m: self.emit_progress(int(p * 0.5), m),
                cancel_cb=self.is_cancelled)
            if self.is_cancelled():
                return None
            base, scale = 50, 0.5
        poly, factor, small = meshing.preview_surface(
            vol, threshold,
            progress_cb=lambda p, m: self.emit_progress(base + int(p * scale), m),
            cancel_cb=self.is_cancelled)
        if self.is_cancelled():
            return None
        return {"role": self.role, "poly": poly, "volume": vol,
                "preview_volume": small, "factor": factor,
                # 作り直しが要るかを UI 側で判断するための控え
                "source": self.volume, "params": self.params}


class MergeWorker(FunctionWorker):
    """位置合わせ済みの 2 ボリュームをボリューム空間で融合する。"""

    def __init__(self, fixed, moving, transform, mode, scratch_dir=None, name=None):
        super().__init__(resample.merge_volumes, fixed, moving, transform, mode=mode,
                         scratch_dir=scratch_dir, name=name)

    def run_task(self):
        volume, info = super().run_task()
        return None if volume is None else {"volume": volume, "info": info}


class ExportWorker(FunctionWorker):
    """フル解像度で 1 回だけメッシュ化し STL を書く。"""

    def __init__(self, volume, path, threshold, target_triangles,
                 smooth_iterations, fill_holes=False, high_quality=False):
        super().__init__(export_volume_to_stl, volume, path, float(threshold),
                         target_triangles=int(target_triangles),
                         smooth_iterations=int(smooth_iterations),
                         fill_holes=bool(fill_holes), high_quality=bool(high_quality))


class ExportDicomWorker(FunctionWorker):
    """ボリュームを CT DICOM シリーズとして書き出す (1000 スライス級は時間がかかる)。"""

    def __init__(self, volume, folder, description=None, threshold=None):
        super().__init__(export_volume_to_dicom, volume, folder,
                         series_description=description, threshold=threshold)


class SaveSessionWorker(FunctionWorker):
    """セッションを保存する。実体コピーを伴うので時間がかかりうる。"""

    def __init__(self, folder, entries, settings, copy_volumes=True):
        super().__init__(session.save_session, folder, entries, settings,
                         copy_volumes=copy_volumes)


class LoadSessionWorker(Worker):
    """セッションを復元する。

    結合結果は memmap を開くだけで即座に戻るが、元 DICOM シリーズは
    フォルダから読み直す必要があるので、そのぶん時間がかかる。
    """

    def __init__(self, folder, scratch_dir=None):
        super().__init__()
        self.folder, self.scratch_dir = folder, scratch_dir
        self._scans: dict = {}

    def run_task(self):
        data = session.load_session(
            self.folder,
            progress_cb=lambda p, m: self.emit_progress(int(p * 0.2), m),
            cancel_cb=self.is_cancelled)
        if data.get("cancelled") or self.is_cancelled():
            return None

        needs = [e for e in data["entries"]
                 if e["kind"] == "dicom" and e.get("was_loaded")]
        for i, entry in enumerate(needs):
            if self.is_cancelled():
                return None
            base = 20 + int(i / max(len(needs), 1) * 80)
            self.emit_progress(base, f"シリーズを読み直し中… {entry['title']}")
            try:
                info = self._find_series(entry["dicom"])
                if info is None:
                    data["problems"].append(
                        f"{entry['title']}: 元のシリーズが見つかりません "
                        f"({entry['dicom'].get('folder', '')})")
                    continue
                entry["info"] = info
                entry["volume"] = dicom_io.load_series(
                    info, self.scratch_dir,
                    progress_cb=lambda p, m, b=base: self.emit_progress(
                        b + int(p * 0.8 / max(len(needs), 1)), m),
                    cancel_cb=self.is_cancelled)
            except Exception as exc:                    # noqa: BLE001
                data["problems"].append(f"{entry['title']}: {exc}")

        self.emit_progress(100, "セッションを復元しました")
        return data

    def _find_series(self, ref):
        folder = ref.get("folder")
        if not folder or not Path(folder).exists():
            return None
        # 同じフォルダの別シリーズが続くことが多いので、走査は 1 回で済ませる
        if folder not in self._scans:
            found = dicom_io.scan_folder(folder, cancel_cb=self.is_cancelled)
            if self.is_cancelled():
                return None
            self._scans[folder] = found
        return next((s for s in self._scans[folder] if s.uid == ref.get("series_uid")),
                    None)


class DiceWorker(FunctionWorker):
    """ボクセル Dice 係数 (オンデマンド、厳密)。"""

    def __init__(self, fixed, moving, threshold, transform):
        super().__init__(dice_score, fixed, moving, threshold, transform=transform)
