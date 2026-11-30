# Upstream bugs and compatibility fixes (for issues / PRs / author mails)

Everything we had to change in third-party repos to run them. Exact diffs against the cloned commit are in
`upstream_patches/<Repo>.patch`. Apply them with `git -C <repo> apply <patch>`.

**How bugs were found:** every method is run through `scripts/baselines/run_neural.sh`, which saves the full log.
A run counts as OK only if the exit code is 0 **and** the output mesh has more than 0 faces. Each fix below comes
from a traceback or an empty output in those logs. Each fix was confirmed by rerunning the same command.

**Test environment:** WSL2 Ubuntu 22.04, Python 3.10, torch 2.1.2+cu118, numpy 1.26.4, scipy (current),
scikit-image (current, ≥0.19), torch_geometric 2.5.3, GTX 1650 4 GB.

**Duplicate check (2026-11-30, GitHub issue search):** no existing issue or PR was found for any item marked
"none found". The search API rate-limited before every item could be checked; those items are marked "not checked".

Severity:
- **BUG**: wrong behaviour on any version.
- **SILENT**: wrong result with no error.
- **COMPAT**: breaks on current library versions; fix is backward-compatible.

---

## 1. NeurCADRecon: crash in the no-ground-truth path (BUG). Highest priority to report.
- Repo: github.com/QiujieDong/NeurCADRecon @ 794a102
- File: `surface_reconstruction/train_surface_reconstruction.py`, mesh-saving block (around lines 90–135)
- **Symptom:** when `--mesh_dir` contains no GT mesh, each mesh export prints
  `name 'euler_num' is not defined` / `Could not generate mesh`. Training finishes (~43 min per shape on a GTX 1650)
  but no mesh is written, even with `--output_any`.
- **Cause:** `cd_l1` and `f1_mu` are initialised to `np.inf` before `if len(gt_path) != 0:`, but `euler_num` is only
  assigned inside that branch (from `utils.eval_reconstruct_gt`). The `--output_any` filename uses `euler_num`,
  so it raises `NameError`. The surrounding `try/except` hides it as a generic message.
- **How found:** two full runs (fandisk, cup34) produced no mesh. The log tail showed the `NameError` text, and
  grepping `euler_num` showed the only assignment is inside the GT branch.
- **Repro:** run `train_surface_reconstruction.py --data_path <any.ply> --mesh_dir <empty dir> --output_any`.
- **Fix:** add `euler_num = -1` next to `cd_l1 = np.inf; f1_mu = np.inf`. See `upstream_patches/NeurCADRecon.patch`.
- **Also worth raising (design, not a bug):** with a GT mesh present, the script keeps the iteration with the lowest
  Chamfer distance *to the GT*. Selecting outputs with ground truth is not possible at test time. Ask the authors
  whether the paper's numbers used this selection or the final iteration.
- Existing issues: none found (5 issues total in the repo, none related).

## 2. SIREN: marching-cubes failure silently produces an empty mesh (SILENT + COMPAT)
- Repo: github.com/vsitzmann/siren @ 4df34ba
- File: `sdf_meshing.py`, `convert_sdf_samples_to_ply`
- **Symptom:** `test_sdf.py` exits successfully and writes a `.ply` with 0 vertices and 0 faces.
- **Cause:** `skimage.measure.marching_cubes_lewiner` was removed in scikit-image 0.19. The call is wrapped in a bare
  `try: ... except: pass`, so the `AttributeError` is swallowed and the zero-initialised arrays are written out.
- **How found:** a mesh-validity check (face count) on all results flagged `siren/bunny.ply` as empty although the
  run reported success. The same `marching_cubes_lewiner` error had already appeared, un-swallowed, in IGR.
- **Fix:** `marching_cubes_lewiner(` → `marching_cubes(` (Lewiner is the default method of `marching_cubes`; same
  return signature). Suggest also replacing the bare `except: pass` with a logged error.
- Existing issues: none dedicated. "lewiner" matches somewhere in the open issue #47 "Reproducibility of SDF"
  (probably in a comment); check before filing.

## 3. SIREN: `--batch_size` larger than the point count → 0-length dataset crash (BUG, robustness)
- File: `dataio.py`, `PointCloud.__len__` returns `coords.shape[0] // on_surface_points`.
- **Symptom:** `ValueError: num_samples should be a positive integer value, but got num_samples=0`.
- **Cause:** the README's `--batch_size=250000` is larger than many point clouds (ours: 6.5k–35k points), so the
  integer division gives 0.
- **Fix suggestion:** `max(1, N // on_surface_points)`, or document that the batch must be ≤ N. We use batch 4096
  (no code change).
- Existing issues: not checked (rate limit).

## 4. IGR: removed scikit-image function (COMPAT) + `points_batch` > N (robustness)
- Repo: github.com/amosgropp/IGR @ a2e43af
- File: `code/utils/plots.py`, `get_surface_trace`: `measure.marching_cubes_lewiner(` → `measure.marching_cubes(`.
  - **How found:** traceback `AttributeError: No skimage.measure attribute marching_cubes_lewiner`.
- `code/reconstruction/run.py`: `np.random.choice(N, points_batch, replace=False)` with the default
  `--points_batch 16384` crashes for clouds with fewer than 16384 points (`Cannot take a larger sample than population`).
  Suggest `min(points_batch, N)`. We pass `--points_batch 4096` (no code change).
- Minor: `run.py` prepends `./reconstruction/` to `--conf`, so absolute config paths fail. Worth documenting.
- `train.plot_frequency` in `setup.conf` is **never read**. `run.py` extracts a mesh at every
  `train.checkpoint_frequency` (default 1000). With the default 100k epochs at resolution 512 that is about 100 full
  mesh extractions per shape. Found because 6 meshes (epochs 0–5000) appeared although `plot_frequency` was set to
  5000. Fix: use `plot_frequency` for `plot_shapes`.
- Existing issues: "lewiner" matches somewhere in open issue #10 "Requirement section outdated"; probably the same
  root cause. Comment there rather than opening a duplicate.

## 5. Points2Surf: three API-drift breakages (COMPAT)
- Repo: github.com/ErlerPhilipp/points2surf @ 1ecb4e3
- `np.int` / `np.float` → `int` / `float` (`source/sdf.py`, `dataset_for_deepsdf.py`). These aliases were removed in
  numpy 1.24. Traceback: `module 'numpy' has no attribute 'int'`.
- `cKDTree.query(..., n_jobs=...)` → `workers=` (`source/sdf.py`, `source/base/point_cloud.py`,
  `source/base/evaluation.py`). Renamed in SciPy 1.6 and removed in 1.9.
  Traceback: `TypeError: Unexpected keyword argument {'n_jobs': 1}`.
- `measure.marching_cubes_lewiner` → `marching_cubes` (`source/sdf.py`). This failed only after about 11 min of
  inference.
- Existing issues: none found for `n_jobs` or `lewiner`. `np.int` matched only #24 (closed, unrelated question).

## 6. POCO: PyG ≥2.4 and NumPy ≥1.24 breakages (COMPAT)
- Repo: github.com/valeoai/POCO @ 7f85ace
- `data.keys` → `data.keys()` (`lightconvpoint/datasets/dataset.py`, `lightconvpoint/utils/transforms.py`).
  In PyG ≥2.4 `keys` is a method. Traceback: `TypeError: argument of type 'method' is not iterable`.
- `lightconvpoint/spatial/sampling/sampling_quantized.py`: `voxel_grid(..., batch=torch.zeros(N))` creates the batch
  tensor on the CPU while `pos` is on the GPU. Newer PyG concatenates them, which gives
  `Expected all tensors to be on the same device`. Fix: `torch.zeros(N, device=data.pos.device)`.
- `np.int` / `np.float` / `np.bool` → builtins (`generate.py`, `eval/…`, `lightconvpoint/datasets/archives/…`).
- Existing issues: none found.

## 7. NKSR: install instructions broken (packaging)
- Repo: github.com/nv-tlabs/NKSR
- The wheel index in the README (`nksr.huangjh.tech`) no longer resolves. PyPI `nksr` is an empty 0.0.0 placeholder.
  The only working route was building `package/` from source with the CUDA 11.8 toolkit
  (see `scripts/baselines/wsl_build_nksr.sh`).
- Existing issues: not checked (rate limit). Likely already reported; search before filing.

## 8. PPSurf: "No reconstruction" even on the bundled example (unconfirmed, do not file yet)
- Repo: github.com/cg-tuwien/ppsurf @ 0784bd0
- In our shared env (torch 2.1, Python 3.10) it fails on its own `datasets/abc_minimal` example, so this is most
  likely our environment and not their bug. We are retesting in a dedicated env built from their `pps.yml`. File
  only if it still fails there.

## 9. ConvONet: build + API-drift breakages (COMPAT)
- Repo: github.com/autonomousvision/convolutional_occupancy_networks @ 838bea5
- **Build:** `setup.py` compiles the shipped, pre-generated `src/utils/libkdtree/pykdtree/kdtree.c`, which is
  generated by an old Cython and does not compile on Python 3.10 (gcc errors in the generated code). The other modules
  are built from `.pyx`. Fix: regenerate it from the repo's own `kdtree.pyx`
  (`cython -3 kdtree.pyx -o kdtree.c`) or list the `.pyx` in `setup.py`. The regenerated file is not in the patch
  because it is generated code.
- `yaml.load(f)` → `yaml.load(f, Loader=yaml.FullLoader)` (`src/config.py`, `src/data/core.py`). PyYAML 6 requires
  `Loader`. Traceback: `TypeError: load() missing 1 required positional argument: 'Loader'`.
- `np.int` / `np.bool` → builtins (`src/utils/binvox_rw.py`, `src/utils/libmesh/inside_mesh.py`, `src/utils/voxels.py`).
- Patch: `upstream_patches/ConvONet.patch` (excludes the regenerated `kdtree.c`).
- Existing issues: not checked yet.

## 10. NDC / UNDC: output frame is undocumented (documentation, not a bug)
- Repo: github.com/czq142857/NDC
- Quick-test mode writes the mesh in **voxel-grid index coordinates** (0…grid_size). The point-cloud loader is called with
  `normalize=False`, so the input must already be centred with unit **bbox diagonal** (the convention of the repo's own
  normaliser and of the example files). Neither is stated in the README. Users feeding other scales silently get
  out-of-distribution input and a mesh in the wrong frame.
- **How found:** a bbox check of every output against the GT showed an offset of about 127.5 for NDC only.
- Suggest documenting it in the README, or adding a `--normalize` flag and writing the output back in the input frame.

## 11. Point2CAD: `generate_segmentation.py` cannot run as shipped (BUG ×3)
- Repo: github.com/prs-eth/point2cad @ 81e15bf, file `point2cad/generate_segmentation.py`. The README says to run it
  inside the ParseNet repo (github.com/Hippogriff/parsenet-codebase @ 223ed93).
- **(a) Missing import:** `torch` is used (`torch.device`, `torch.load`, `torch.unique`, …) but never imported →
  `NameError`. Fix: `import torch`.
- **(b) Wrong import:** `from src.segment_utils import rotation_matrix_a_to_b`. ParseNet's `src/segment_utils.py` does
  not define it (`ImportError`). Module-level definitions exist in `src/fitting_utils.py` and `src/utils.py`, and they
  are the same as Point2CAD's own `utils.rotation_matrix_a_to_b` apart from formatting. Fix: import it from
  `src.fitting_utils`.
- **(c) `--with_normals` is unusable:**
  - It is declared `type=bool`, so any non-empty string, including `False`, gives True (standard argparse pitfall).
    Fix: `action="store_true"`.
  - With normals, `np.loadtxt` returns 6 columns, but `normalize_points` applies a 3×3 PCA rotation to all columns,
    so it cannot work. The normals would also need rotating.
- **Missing dependency:** ParseNet's `src/` imports `lapsolver`, `lap`, `h5py`, `transforms3d` and `ipdb`. None are
  in Point2CAD's `build/requirements.txt`. Found with `scripts/baselines/check_imports.py`.
- **Not a bug, worth documenting:** both scripts PCA-rotate and rescale the points, and the output meshes stay in that
  frame. We invert it with Point2CAD's own functions (`scripts/baselines/p2c_io.py`).
- **How found:** running the README pipeline on our shapes. Each traceback in turn.
- **(d) CPU runs impossible, although the README says "Running without a GPU is also very feasible":**
  - `torch.load(pth_path)` has no `map_location`, so the CUDA-saved checkpoint fails on CPU. Fix:
    `map_location=device`.
  - ParseNet's `src/PointNet.py` `get_graph_feature` creates tensors on a hard-coded CUDA device
    (`RuntimeError: No CUDA GPUs are available`). So the segmentation step needs a GPU; only `main.py` runs on CPU.
- Patch: `upstream_patches/Point2CAD.patch` (a, b, d). Existing issues: not checked yet.

## 12. DSE Meshing: input size hard-coded to 10,000 points + missing dependency (BUG)
- Repo: github.com/mrakotosaon/dse-meshing @ 51bd45f
- `logmap_alignment/align_patches.py` (lines ~119–124) allocates its shared arrays as `RawArray(..., 10000*...)` and
  reshapes to `(10000, …)`, the size of the authors' test clouds. Any other point count crashes with
  `could not broadcast input array from shape (6475,31,3) into shape (10000,31,3)`; a larger cloud also crashes.
  `n_points` is already computed on the line above. Fix: use `n_points` instead of 10000.
- Same file: `multiprocessing.Pool(64)` is hard-coded. On a 12-core / 3.6 GB machine that forks 64 workers.
  Fix: `Pool(min(64, os.cpu_count()))` (does not change results).
- `logmap_estimation/eval_network.py` and `logmap_alignment/*` import `sklearn.neighbors.KDTree`, but scikit-learn is
  not in the README's install list (`ModuleNotFoundError: No module named 'sklearn'`).
- `triangle_selection/select.py` **shadows the standard-library module `select`**. `python triangle_selection/select.py`
  puts that folder first on `sys.path`, so `import numpy` → `platform` → `subprocess` → `import select` loads the
  repo script instead of the stdlib module, and the import chain crashes
  (`cannot import name 'float64' from 'numpy'`). Fix: rename the script (e.g. `select_triangles.py`). We run it via
  `runpy.run_path` without modifying it.
- Not a bug, worth documenting: every stage processes **all** `.xyz` files in the hard-coded `data/test_data/`.
- **How found:** running the README pipeline on our 6,475-point fandisk. Missing modules found with
  `check_imports.py`.
- Patch: `upstream_patches/DSE_Meshing.patch`. Existing issues: not checked yet.

---

### Not bugs (our configuration choices, documented in SETUP_LOG.md)
- Smaller batch sizes and resolutions to fit a 4 GB GPU (PPSurf `rec_batch_size`, P2S batch 100, IGR/SIREN resolution).
- P2S needs `--modelpostfix _model_149.pth`. This is in their `experiments/eval_p2s_vanilla.sh`; we missed it at first.
