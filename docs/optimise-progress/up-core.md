# up-core progress (app/core, app/workers, run.py, tests)

Branch `perf/optimise-core` in the upstream submodule, from 02cad6c. Status: done.

## How to measure

    python bench/bench_core.py make DATA                 # 2 series, 512x512x241, 0.5 mm
    python bench/bench_core.py run DATA before.json --app <checkout of 02cad6c>
    python bench/bench_core.py run DATA after.json
    python bench/bench_core.py compare before.json after.json

`run` keeps the best of N (default 5) and fingerprints every output (volume bytes, geometry,
meta, STL file hash, DICOM element hash, DICOM file bytes with fixed UIDs and clock, session
manifest, restored volumes). `compare` prints the speedup and whether each output is identical.
Partial runs (`--only`) print "not run" for skipped outputs.

The machine is shared with other workers, so single runs are noisy (the same base code varied
by up to 40% between runs). Every number below comes from base and new runs interleaved back to
back, best time over all rounds.

## Results

| path | base s | new s | speedup | time cut | per-round speedups | runs per side |
|---|---|---|---|---|---|---|
| scan | 0.260 | 0.307 | 0.85x | -18% | 0.54 to 1.34 | 50 |
| load | 2.597 | 0.994 | 2.61x | 62% | 1.92 to 3.30 | 20 |
| merge | 1.540 | 0.696 | 2.21x | 55% | 1.32 to 3.39 | 50 |
| sample_plane | 0.047 | 0.020 | 2.36x | 58% | 1.08 to 3.12 | 95 |
| surface_metric | 0.026 | 0.027 | 0.97x | -3% | 0.60 to 1.22 | 95 |
| dice | 2.645 | 0.098 | 27.00x | 96% | 21.94 to 34.87 | 20 |
| segment | 2.665 | 0.516 | 5.17x | 81% | 3.75 to 6.95 | 20 |
| preview_mesh | 1.195 | 0.251 | 4.75x | 79% | 4.30 to 6.24 | 20 |
| export_stl | 2.082 | 1.103 | 1.89x | 47% | 1.48 to 2.68 | 50 |
| export_dicom | 2.537 | 0.525 | 4.84x | 79% | 4.84 to 6.81 | 20 |
| session_save | 0.089 | 0.086 | 1.04x | 4% | 0.70 to 1.39 | 50 |
| session_restore | 2.955 | 1.457 | 2.03x | 51% | 1.56 to 2.51 | 20 |

Best time over all interleaved rounds (10 rounds for the paths in the focused runs, 4 for the
rest; base and new always run the same number of times). Per-round speedups show the noise.
scan, surface_metric and session_save run the same code as base: an in-process A/B of
scan_folder (30 alternating runs each) gives best 1.06x, median 0.95x, so the 0.85x above is
cross-process noise, not a regression.

Paths reaching at least 2x (time halved): load, merge, sample_plane, dice, segment,
preview_mesh, export_dicom, session_restore. export_stl reaches 1.89x at best (47% less time).

All outputs are identical to 02cad6c in every round: volumes (bytes, geometry, meta), merge
grid and plane, 2D planes, surface metric, Dice, segmentation, preview mesh, STL file bytes,
DICOM files byte for byte (fixed UIDs and clock), session manifest and restored volumes.

Extra equality checks done along the way:

- 575 randomised old-vs-new cases (merge modes, rotations, planes outside the volume, Dice,
  segmentation): identical.
- 16-bit HU fast path: every stored value (65536) for 316 dtype / intercept combinations.
- inv44: bit identical to base on 30001 matrices, same LinAlgError on singular ones.
- VTK STDThread SMP backend: STL, preview mesh and a small export with fill holes and both
  decimators identical to the sequential backend; progress and cancel callbacks still arrive
  on the calling thread.
- Error paths on Windows: a bad slice during load and a failing slice write during DICOM export
  raise the original error and leave no files behind (see "Behaviour notes").

### Paths that do not reach 2x, and why

- scan (about 1.0x): about 85% of the time is pydicom's header parser (`dcmread`, pure Python,
  holds the GIL). Threads do not help and a process pool costs more than a typical scan.
  Getting 2x would need a custom DICOM header parser, which is a correctness risk.
- surface_metric (about 1.0x): the time is scipy's cKDTree build and query (C++, already
  multi-threaded with `workers=-1`). Faster tree options were checked and give the same
  distances, but the gain is small and not worth the risk.
- session_save (about 1.05x): copying the merged volume (disk I/O) and summing file sizes.
- export_stl (1.7x to 1.9x): what is left is VTK C++: FlyingEdges, windowed sinc smoothing,
  the sequential consistency pass of vtkPolyDataNormals, and vtkSTLWriter (one fwrite per
  triangle, about 0.5 s). Switching VTK's SMP backend to threads already sped up what VTK can
  parallelise. Writing the STL with numpy would be faster but not byte identical across
  platforms (VTK computes facet normals in C++, and clang may fuse multiply-adds on arm64).
  Skipping point normals skips the consistency pass and changes the triangle order, so it
  was rejected.

## What changed (commits, oldest first)

- bench script (`bench/bench_core.py`) and DICOM byte comparison.
- memory.check_total removed (unused) with its test.
- volume.downsample: integer strided sums on threads.
- dicom_io.load_series: slices read on threads; 16-bit slices go to HU with one clip and a
  wrapping 16-bit add straight into the memmap.
- resample/blend: valid mask from the reslice stencil, whole-slab vectorised blend.
- metrics.dice_score: chunked reslice instead of per-slice updates.
- segment: label only the bounding box of the mask.
- export_dicom: constant elements encoded once; per-slice elements re-encoded; slices converted
  and written on a small thread pool.
- meshing: VTK SMP backend set to STDThread (unless `VTK_SMP_BACKEND_IN_USE` is set).
- LoadSessionWorker scans each folder once; simple workers built on FunctionWorker.
- Error cleanup fix for the threaded loader and the in-place blend (Windows).
- Compaction of app/core, app/workers, run.py and the tests.

## Behaviour notes for review

- VTK SMP backend: `import app.core.meshing` switches VTK's SMP backend to STDThread for the
  whole process. Outputs checked identical; it also affects any other VTK SMP filter the UI runs.
- DICOM export stages all slices before publishing them in order. A write failure or cancellation
  removes only this run's temporary files. If a replacement fails, earlier replacements stand
  and later destinations remain untouched.
- Removed helpers nothing calls (checked app/ui, app/main.py, macos/ and both test trees):
  `RigidTransform.clone`, `RigidTransform.inverse_matrix`, `transform.AXES` / `ROT_AXES` /
  `AXIS_LABELS`, `segment.mask_stats`, `Volume.is_axis_aligned`, `volume.cleanup_scratch`,
  `memory.check_total`, and the ASCII branch of `write_stl` (export always wrote binary).
- UI strings with an em dash keep identical text through `\u2014` escapes in the source.

## Tests before review

- upstream `tests`: 45 passed (base: 79, of which 74 in scope; the in-scope tests were consolidated into
  fewer, parametrised tests with every base assertion kept).
- wrapper `tests` (worktree root): identical to the base, run file by file and test by test (one process per
  test): 83 passed, 2 failed in test_updater (already failing at base: test_install_problem,
  test_schedule_swap_waits_for_exit_then_replaces), 67 tests in test_center_axes, test_measure,
  test_move_gizmo, test_timeline and test_view_cube crash with a VTK OpenGL access violation
  here (no display on Windows), exactly as at base.

## Line counts before review

Scope: app/core, app/workers, run.py, upstream tests minus test_series_panel.py, gui_drive.py,
preview_mode_drive.py, smoke_qt_vtk.py. Counted with `wc -l` style totals (blank lines included).

| | total lines | non-blank lines |
|---|---|---|
| base 02cad6c | 3728 | 3026 |
| before review | 2606 | 2156 |
| change | -30.1% | -28.7% |

The initial changes met the 30% target on total lines. `bench/bench_core.py` and this note are
outside the scope and not counted.

## Review round 2

- Parallel DICOM writers use exclusive temporary files. Tests cover a blocked first destination
  and cancellation while writes drain, with existing files in both cases.
- Mixed integer and float pixel elements go through pydicom, including double precision.
- Downsampling uses the actual slab depth. All 1,944 shape and factor comparisons with
  `02cad6c` matched, including errors for undersized in-plane dimensions.
- Windows, best of five against `02cad6c`: load 2.895 to 1.976 s (1.47x), DICOM export
  2.673 to 1.290 s (2.07x). All fingerprints matched, including the exact bytes of
  401 DICOM files with fixed UIDs and clock.
- Upstream passed all 73 tests. The Windows wrapper rerun passed 260 with only the two
  known updater failures. A named-view persistence test failed once, then passed in
  isolation on both builds and in the full rerun.

## Left for the parent

- Codex review of the branch (this worker does not start reviewers).
- macOS check: only Windows was available here; the macOS CI is the real Mac check.
