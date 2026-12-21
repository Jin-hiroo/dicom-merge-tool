"""app/core と app/workers のベンチマークと出力一致チェック。

    python bench/bench_core.py make  DATA            # 合成 DICOM を作る (1 回だけ)
    python bench/bench_core.py run   DATA OUT.json [--app DIR] [--repeat 5] [--only a,b]
    python bench/bench_core.py compare BEFORE.json AFTER.json

run は各処理を repeat 回実行して最良時間を記録し、出力の指紋 (ハッシュ) も残す。
--app で読み込むコードの場所を切り替えられるので、変更前のチェックアウトと
同じデータ・同じ手順で比べられる。compare は時間の比と指紋の一致を表示する。
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import re
import shutil
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SIZE = 512                      # 1 スライスの画素数 (SIZE x SIZE)
SPACING = (0.5, 0.5, 0.5)       # mm
OFFSET = (7.0, -4.0, 11.0)      # B の記録位置のずれ (make_phantom と同じ)


# ----------------------------------------------------------------------
def make(data: Path) -> None:
    """512x512、0.5mm 等方の 2 シリーズ (各 241 スライス) を書く。"""
    sys.path.insert(0, str(HERE.parent))
    from tests.make_phantom import phantom_hu, write_series

    if data.exists():
        shutil.rmtree(data)
    x0 = -(SIZE // 2) * SPACING[0]
    xs = x0 + SPACING[0] * np.arange(SIZE)
    yy, xx = np.meshgrid(xs, xs, indexing="ij")

    def sample(z0):
        nz = int(120 / SPACING[2]) + 1
        vol = np.empty((nz, SIZE, SIZE), np.int16)
        for k in range(nz):
            vol[k] = phantom_hu(xx, yy, np.full_like(xx, z0 + SPACING[2] * k))
        return vol

    write_series(data / "seriesA", sample(0.0), (x0, x0, 0.0), SPACING,
                 "PHANTOM A (lower)")
    rec_b = (x0 + OFFSET[0], x0 + OFFSET[1], 80.0 + OFFSET[2])
    write_series(data / "seriesB", sample(80.0), rec_b, SPACING,
                 "PHANTOM B (upper)")
    print("wrote", data)


# ----------------------------------------------------------------------
def _sha(h, arr) -> None:
    arr = np.asarray(arr)
    if arr.ndim == 3:
        for z in range(arr.shape[0]):
            h.update(np.ascontiguousarray(arr[z]).tobytes())
    else:
        h.update(np.ascontiguousarray(arr).tobytes())


def vol_fp(v) -> dict:
    h = hashlib.sha256()
    _sha(h, v.array)
    return {"sha": h.hexdigest(), "dtype": str(v.array.dtype),
            "shape": list(v.shape_zyx), "spacing": [float(s) for s in v.spacing],
            "origin": [float(s) for s in v.origin],
            "direction": np.asarray(v.direction, float).tolist(),
            "name": v.name, "meta": _jsonable(v.meta)}


def poly_fp(poly) -> dict:
    from vtkmodules.util import numpy_support as ns
    h = hashlib.sha256()
    if poly.GetNumberOfPoints():
        h.update(ns.vtk_to_numpy(poly.GetPoints().GetData()).tobytes())
    h.update(ns.vtk_to_numpy(poly.GetPolys().GetOffsetsArray()).tobytes())
    h.update(ns.vtk_to_numpy(poly.GetPolys().GetConnectivityArray()).tobytes())
    n = poly.GetPointData().GetNormals()
    if n is not None:
        h.update(ns.vtk_to_numpy(n).tobytes())
    return {"sha": h.hexdigest(), "points": poly.GetNumberOfPoints(),
            "polys": poly.GetNumberOfPolys()}


def file_sha(p) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


# UID と時刻は毎回変わるので比較から外す
VOLATILE = {"SOPInstanceUID", "SeriesInstanceUID", "FrameOfReferenceUID",
            "MediaStorageSOPInstanceUID", "ImplementationClassUID",
            "ContentDate", "ContentTime", "StudyDate", "StudyTime",
            "FileMetaInformationGroupLength"}


def dicom_dir_fp(folder) -> dict:
    import pydicom
    h = hashlib.sha256()
    files = sorted(Path(folder).glob("*.dcm"))
    for f in files:
        ds = pydicom.dcmread(str(f))
        h.update(f.name.encode())
        for elem in list(ds.file_meta) + list(ds):
            if elem.keyword in VOLATILE:
                continue
            h.update(f"{elem.tag}{elem.VR}".encode())
            if elem.keyword == "PixelData":
                h.update(elem.value)
            else:
                h.update(repr(elem.value).encode())
        h.update(ds.preamble or b"")
    return {"files": len(files), "sha": h.hexdigest()}


def _jsonable(o):
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, Path):
        return o.name
    return o


def _strip_paths(o, data: Path):
    """出力先ごとに変わるパスを相対にそろえる。"""
    if isinstance(o, dict):
        return {k: _strip_paths(v, data) for k, v in o.items()}
    if isinstance(o, list):
        return [_strip_paths(v, data) for v in o]
    if isinstance(o, str) and (os.sep in o or "/" in o):
        try:
            o = Path(o).resolve().relative_to(data.resolve()).as_posix()
        except ValueError:
            o = Path(o).name
        # scratch のファイル名は毎回乱数 (new_memmap) なので伏せる
        return re.sub(r"_[0-9a-f]{10}\.raw$", "_<id>.raw", o)
    return o


# ----------------------------------------------------------------------
def run(data: Path, out: Path, repeat: int, only: set | None) -> None:
    from app.core import (blend, dicom_io, export_dicom, export_stl, meshing,
                          metrics, resample, segment, session)
    from app.core.transform import RigidTransform
    from app.workers.tasks import LoadSessionWorker

    work = out.parent / (out.stem + "_work")
    if work.exists():
        shutil.rmtree(work)
    scratch = work / "scratch"
    scratch.mkdir(parents=True)
    corr = RigidTransform(tx=-OFFSET[0], ty=-OFFSET[1], tz=-OFFSET[2]).matrix()
    rot = RigidTransform(tx=-OFFSET[0] + 0.3, ty=-OFFSET[1], tz=-OFFSET[2],
                         rx=4.0, ry=-3.0, rz=7.0, center=(0.0, 0.0, 100.0)).matrix()
    times: dict = {}
    fps: dict = {}

    def bench(name, fn, cleanup=None):
        if only and name not in only:
            return None
        best, result = float("inf"), None
        for i in range(repeat):
            if cleanup and i:
                cleanup()
            gc.collect()
            t0 = time.perf_counter()
            result = fn()
            best = min(best, time.perf_counter() - t0)
        times[name] = best
        print(f"{name:16s} {best:8.3f} s", flush=True)
        return result

    def rm(*paths):
        def _do():
            gc.collect()
            for p in paths:
                p = Path(p)
                if p.is_dir():
                    shutil.rmtree(p, ignore_errors=True)
                elif p.exists():
                    p.unlink()
            for p in scratch.glob("*.raw"):
                if p.name not in keep:
                    try:
                        p.unlink()
                    except OSError:
                        pass
        return _do
    keep: set = set()

    found = bench("scan", lambda: dicom_io.scan_folder(data))
    found = found if found is not None else dicom_io.scan_folder(data)
    found.sort(key=lambda s: s.description)
    fps["scan"] = [_strip_paths(_jsonable({k: v for k, v in s.__dict__.items()
                                           if k != "files"}), data) |
                   {"files": [[float(a), Path(b).name] for a, b in s.files]}
                   for s in found]
    info_a, info_b = found

    vols = bench("load", lambda: (dicom_io.load_series(info_a, scratch),
                                  dicom_io.load_series(info_b, scratch)),
                 cleanup=rm())
    va, vb = vols if vols else (dicom_io.load_series(info_a, scratch),
                                dicom_io.load_series(info_b, scratch))
    keep.update({va.path.name, vb.path.name})
    fps["load"] = [vol_fp(va), vol_fp(vb)]

    merged, _ = bench("merge", lambda: resample.merge_volumes(
        va, vb, corr, mode=blend.MODE_FEATHER, scratch_dir=scratch), cleanup=rm()) \
        or resample.merge_volumes(va, vb, corr, mode=blend.MODE_FEATHER,
                                  scratch_dir=scratch)
    keep.add(merged.path.name)
    fps["merge"] = {"feather": vol_fp(merged)}
    if not only or "merge" in only:
        for mode in (blend.MODE_MAX, blend.MODE_MEAN):
            m, info = resample.merge_volumes(va, vb, corr, mode=mode,
                                             scratch_dir=scratch)
            fps["merge"][mode] = vol_fp(m) | {"info": _jsonable(
                {k: v for k, v in info.items() if k != "grid"})}
            del m
        m, info = resample.merge_volumes(va, vb, rot, mode=blend.MODE_FEATHER,
                                         scratch_dir=scratch)
        fps["merge"]["rotated"] = vol_fp(m)
        del m
        grid = resample.compute_output_grid(va, vb, rot)
        fps["merge"]["grid"] = _jsonable({k: v for k, v in grid.items()})
        vals, mask = resample.sample_plane(vb, 1, 3.0, grid["bounds"], 300, 220, rot)
        fps["merge"]["plane"] = hashlib.sha256(vals.tobytes() + mask.tobytes()).hexdigest()
        rm()()

    fpoly, _, fsmall = meshing.preview_surface(va, 250)
    mpoly, _, msmall = meshing.preview_surface(vb, 250)

    def planes():
        # 2D 重ね合わせビューと同じく、プレビュー用の縮小ボリュームを 3 断面で引く
        bounds = resample.compute_output_grid(fsmall, msmall, rot)["bounds"]
        out = []
        for axis, pos in ((2, 100.0), (1, 3.0), (0, -5.0)):
            out.append(resample.sample_plane(fsmall, axis, pos, bounds, 400, 300))
            out.append(resample.sample_plane(msmall, axis, pos, bounds, 400, 300, rot))
        return out
    res = bench("sample_plane", planes)
    if res is not None:
        fps["sample_plane"] = hashlib.sha256(b"".join(
            v.tobytes() + m.tobytes() for v, m in res)).hexdigest()

    def metric():
        m = metrics.SurfaceMetric(fpoly, mpoly)
        return [m.evaluate(t) for t in (None, corr, rot)]
    res = bench("surface_metric", metric)
    fps["surface_metric"] = res if res is not None else metric()

    def dice():
        return [metrics.dice_score(va, vb, 250, corr),
                metrics.dice_score(va, vb, 250, rot)]
    res = bench("dice", dice)
    if res is not None or not only:
        fps["dice"] = res if res is not None else dice()

    def seg():
        return segment.clean_volume(merged, 250, largest_component=True,
                                    scratch_dir=scratch)
    cleaned = bench("segment", seg, cleanup=rm())
    if cleaned is not None:
        fps["segment"] = {"largest": vol_fp(cleaned)}
        del cleaned
        rm()()
        isl = segment.clean_volume(merged, 250, min_island_voxels=5000,
                                   scratch_dir=scratch)
        fps["segment"]["islands"] = vol_fp(isl)
        del isl
        rm()()

    res = bench("preview_mesh", lambda: meshing.preview_surface(merged, 250))
    if res is not None:
        fps["preview_mesh"] = {"poly": poly_fp(res[0]), "factor": res[1],
                               "small": vol_fp(res[2])}
        del res

    stl = work / "out.stl"
    res = bench("export_stl", lambda: export_stl.export_volume_to_stl(merged, stl, 250),
                cleanup=rm(stl))
    if res is not None:
        fps["export_stl"] = {"sha": file_sha(stl),
                             "stats": _strip_paths(_jsonable(res), work)}

    ddir = work / "dicom"
    res = bench("export_dicom",
                lambda: export_dicom.export_volume_to_dicom(merged, ddir),
                cleanup=rm(ddir))
    if res is not None:
        fps["export_dicom"] = dicom_dir_fp(ddir) | {"info": {
            k: _jsonable(v) for k, v in res.items()
            if k in ("files", "slices", "series_description", "spacing",
                     "shape_xyz", "thresholded")}}
        thr = work / "dicom_thr"
        export_dicom.export_volume_to_dicom(merged, thr, threshold=250)
        fps["export_dicom"]["thresholded"] = dicom_dir_fp(thr)
        shutil.rmtree(thr)
        # UID と時刻を固定すれば、ファイルのバイト列そのものを比べられる
        import datetime as real_dt
        import itertools
        counter = itertools.count(1)

        class FixedClock:
            class datetime:
                @staticmethod
                def now():
                    return real_dt.datetime(2026, 1, 2, 3, 4, 5)
        saved = export_dicom.generate_uid, export_dicom.datetime
        export_dicom.generate_uid = lambda *a, **k: f"1.2.826.0.1.3680043.8.498.{next(counter)}"
        export_dicom.datetime = FixedClock
        try:
            fixed = work / "dicom_fixed"
            export_dicom.export_volume_to_dicom(merged, fixed, threshold=-500)
        finally:
            export_dicom.generate_uid, export_dicom.datetime = saved
        h = hashlib.sha256()
        for f in sorted(fixed.glob("*.dcm")):
            h.update(f.read_bytes())
        fps["export_dicom"]["bytes"] = h.hexdigest()
        shutil.rmtree(fixed)

    class Entry:
        def __init__(self, title, merged_, volume, dicom_ref=None, color=None):
            self.title, self.role, self.merged = title, "", merged_
            self.volume, self.dicom_ref, self.color = volume, dicom_ref, color
            self.meta = {"n": 1}

    entries = [Entry("A", False, va, {"folder": str(data), "series_uid": info_a.uid}),
               Entry("B", False, vb, {"folder": str(data), "series_uid": info_b.uid},
                     color=(0.9, 0.38, 0.38)),
               Entry("M", True, merged)]
    sdir = work / "session"
    res = bench("session_save", lambda: session.save_session(
        sdir, entries, {"segment": {"threshold": 250}}, copy_volumes=True),
        cleanup=rm(sdir))
    if res is not None:
        man = json.loads((sdir / session.MANIFEST).read_text(encoding="utf-8"))
        man.pop("saved_at")
        fps["session_save"] = {"manifest": _strip_paths(man, work),
                               "info": _strip_paths(_jsonable(
                                   {k: v for k, v in res.items() if k != "folder"}), work)}

        def restore():
            return LoadSessionWorker(sdir, scratch).run_task()
        back = bench("session_restore", restore, cleanup=rm())
        if back is not None:
            fps["session_restore"] = {
                "entries": [vol_fp(e["volume"]) for e in back["entries"]
                            if e.get("volume") is not None],
                "problems": back["problems"]}
            del back

    import app
    out.write_text(json.dumps({"app": str(Path(app.__file__).parent),
                               "times": times, "fingerprints": fps,
                               "repeat": repeat}, indent=1, ensure_ascii=False),
                   encoding="utf-8")
    gc.collect()
    shutil.rmtree(work, ignore_errors=True)


def compare(a: Path, b: Path) -> int:
    ra, rb = (json.loads(p.read_text(encoding="utf-8")) for p in (a, b))
    print(f"{'benchmark':16s} {'before':>9s} {'after':>9s} {'speedup':>8s} {'time cut':>9s}")
    for k, t0 in ra["times"].items():
        t1 = rb["times"].get(k)
        if t1:
            print(f"{k:16s} {t0:9.3f} {t1:9.3f} {t0 / t1:7.2f}x {100 * (1 - t1 / t0):8.1f}%")
    bad = 0
    for k, v in ra["fingerprints"].items():
        if k not in rb["fingerprints"]:
            print(f"output {k:16s} not run")
            continue
        same = rb["fingerprints"][k] == v
        bad += not same
        print(f"output {k:16s} {'identical' if same else 'DIFFERENT'}")
    return 1 if bad else 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["make", "run", "compare"])
    ap.add_argument("a")
    ap.add_argument("b", nargs="?")
    ap.add_argument("--app", default=str(HERE.parent))
    ap.add_argument("--repeat", type=int, default=5)
    ap.add_argument("--only", default="")
    args = ap.parse_args()
    if args.cmd == "make":
        make(Path(args.a))
    elif args.cmd == "run":
        sys.path.insert(0, str(Path(args.app).resolve()))
        run(Path(args.a), Path(args.b), args.repeat,
            set(filter(None, args.only.split(","))) or None)
    else:
        sys.exit(compare(Path(args.a), Path(args.b)))
