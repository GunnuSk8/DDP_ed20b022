# Baseline setup log

How every baseline in `other_approaches/` was made runnable on this laptop, what was decided and why,
and what was verified. Written as the work was done (2026-11-30). Companion files:
`SOURCES.md` (where each repo/weight came from), `../TESTING_STATUS.md` (one-line status per method).

## System

| Item | Value |
|---|---|
| OS | Windows 11 Home (10.0.26300) + WSL2 Ubuntu 22.04.5 (WSL 2.4.11) |
| CPU / RAM | Ryzen 5 5600H (12 threads) / 7.3 GB |
| GPU | GTX 1650 4 GB, driver 581.83 (CUDA 13.0 capable); CUDA toolkit 12.9 on Windows |
| Disk | ~60 GB free on C: at start |
| Toolchains | Visual Studio 2022 17.13, CMake 3.28, 7-Zip; WSL: gcc, cmake, git |
| Constraint | No admin on Windows conda (`C:\anaconda3` is all-users) and no sudo in WSL (password-protected) → nothing was installed system-wide |

## Phase 0 — base setup

1. **WSL swap.** Created `C:\Users\Guneet Khalsa\.wslconfig` with `[wsl2] swap=8GB` (memory left at default 50% ≈ 3.6 GB).
   Why: compiling CUDA/C++ extensions spawns several 1–2 GB compiler processes; default 1 GB swap leads to OOM kills.
   Raising the memory limit instead would starve Windows on a 7.3 GB machine.
   Verified: `free -h` in WSL shows Mem 3.6 GiB, Swap 8.0 GiB. Reverse: delete the file, `wsl --shutdown`.
   Builds also use `MAX_JOBS=2`.
2. **GPU in WSL.** `nvidia-smi` inside WSL shows the GTX 1650 → CUDA passthrough works, no extra install needed.
3. **Miniforge in WSL** (no sudo needed): `~/miniforge3`, conda 26.9.4, mamba 2.9.0, `auto_activate=false`.
   `sudo apt install` was not possible (needs the user's password), so WSL tools come from conda instead.
4. **Normalised test inputs.** `scripts/baselines/normalize.py` (thesis_env) → `test_data/normalized/`.
   Each mesh centred at the origin and scaled so the longest bbox side = 1 (fits [-0.5, 0.5]³).
   Point cloud = mesh vertices + libigl per-vertex normals (same input as the thesis pipeline).
   Files per shape: `<s>_gt.ply` (mesh), `<s>_pts.ply`, `<s>_pts.xyz` (x y z nx ny nz), `<s>_pts.npy`.

   | Shape | Source | Vertices | Faces |
   |---|---|---|---|
   | bunny | Jacobson `stanford-bunny.obj` | 34,834 | 69,451 |
   | fandisk | Jacobson `fandisk.obj` (sharp features) | 6,475 | 12,946 |
   | cup34 | Famous noise-free `Cup34.ply` | 9,602 | 19,204 |

5. **Outputs** go to `results/<method>/<shape>.*` (gitignored). Run scripts live in `scripts/baselines/` (committed).

## Phase 1 — classical methods (Windows unless noted)

### Screened Poisson — official exe
- Downloaded `AdaptiveSolvers.x64.zip` (PoissonRecon v18.76, Kazhdan's site) → `classical/PoissonRecon/bin_win64/AdaptiveSolvers.x64/`.
  No build needed. Contains `PoissonRecon.exe`, `SSDRecon.exe`, `SurfaceTrimmer.exe`, …
- Command: `PoissonRecon.exe --in <s>_pts.ply --out results/screened_poisson_exe/<s>.ply --depth 9 --density`
- Issue found: `SurfaceTrimmer --trim 7` produced **empty** meshes. Cause: density values on these shapes are only
  4.4–7.3 (few input points), so a threshold of 7 removes almost everything. Decision: test shapes are closed, so
  **no trimming**; the untrimmed Poisson surface is the result. Trimming should be revisited for open/partial data.
- Result: OK on all 3 (1–2.4 s each).

### Instant Meshes — official exe (remeshing/simplification baseline)
- Downloaded `instant-meshes-windows.zip` → `simplification/InstantMeshes/bin_win64/Instant Meshes.exe`.
- CLI flags read from `src/main.cpp`: `-r 6 -p 6` = triangle mesh (posy 6 is mapped to 3 internally), `-d` deterministic,
  `-b` align to boundaries, `-v` target vertex count.
- Command: `"Instant Meshes.exe" -r 6 -p 6 -d -b -v <25% of input verts> -o results/instant_meshes/<s>.obj <s>_gt.ply`
- Result: OK on all 3 (<1 s), hits target vertex count within ~1%.

### PolyFit — official Python wheel (no build)
- GitHub release v1.6.0 ships `polyfit-1.6.0-cp310-cp310-win_amd64.whl` → installed into `thesis_env` (Python 3.10).
  Verified on PolyFit's own `data/toy_data.bvg` (42 faces).
- PolyFit needs **pre-extracted planar segments** (vg/bvg format; normally made in the Mapple GUI). Decision:
  generate them automatically with iterative Open3D RANSAC (`segment_plane`, dist 0.005, ≥ max(50, N/200) points,
  ≤ 100 planes), write a `.vg` file, then call `polyfit.reconstruct(..., SCIP, 0.43, 0.27, 0.3)` (paper defaults).
  Implemented as `polyfit_ransac` in `scripts/baselines/run_classical.py`.
- Result: fandisk OK (27 planes, 2.9 s), cup34 OK (44 planes, 104 s). **bunny: stopped after >11 min CPU** — a curved
  shape gives 100 planes and a huge integer program. PolyFit is only meaningful for piecewise-planar (CAD-like) shapes.

### Library methods — `scripts/baselines/run_classical.py` (thesis_env, nothing to install)
Usage: `python scripts/baselines/run_classical.py <method|all> <shape> [--ratio 0.25]`

| Method | Library call | Parameters (normalised units) |
|---|---|---|
| bpa_o3d | Open3D ball pivoting | radii = [1, 2, 4] × mean NN spacing |
| poisson_o3d | Open3D Poisson | depth 9 |
| alpha_o3d | Open3D alpha shape | alpha = 4 × mean NN spacing |
| spsr_pml | pymeshlab screened Poisson | depth 9 |
| bpa_pml | pymeshlab ball pivoting | defaults (auto radius) |
| rimls_pml | pymeshlab RIMLS + marching cubes | resolution 200 |
| apss_pml | pymeshlab APSS + marching cubes | resolution 200 |
| polyfit_ransac | Open3D RANSAC → PolyFit | see above |
| qem_pml | pymeshlab quadric edge collapse | target 25%, preserve boundary/normal/topology, planar quadric |
| vertex_clustering_o3d | Open3D vertex clustering | voxel size bisected to ~25% vertices |
| isotropic_remesh_pml | pymeshlab isotropic remeshing | target edge = 1% of bbox diagonal |

Result: all OK on all 3 shapes (except PolyFit on bunny, above); each < 5 s.

### Power Crust — built from source in WSL
- `make` in `classical/PowerCrust` (WSL gcc). `powercrust` builds; the auxiliary `simplify` tool fails
  (`powershape.C` uses pre-standard `<iostream.h>`) — not needed for reconstruction, left unfixed.
- Input must be plain `x y z` (no normals); writes `pc.off` in the working directory.
  Wrapper: `scripts/baselines/run_powercrust.sh` (WSL) → `results/powercrust/<s>.off`.
- Result: OK on all 3 (1.9 s, 2.7 s, 12.5 s). Note: output vertices are power-diagram vertices, **not** the input points
  (Power Crust does not interpolate).

### Delaunay Sculpting (Shapehull) — `sculpt.exe`
- 32-bit Qt4 **GUI-only** application (no command-line mode). Static dependency check: every imported DLL is either
  bundled in the folder or the VC++ 2008 (VC90) runtime, which is present in WinSxS → it should start.
- Decision: **not automated and not executed by me** (GUI, 2015-era unsigned binary). Run it manually: open
  `sculpt.exe`, load an `.xyz` point file (examples in its `data/`), export the mesh.

### Not done in Phase 1
- Probabilistic Quadrics: header-only C++ library, no executable; QEM is already covered by pymeshlab. Skipped.
- CGAL methods (Advancing Front / Scale-Space on whole cloud, BallMerge, VSA, RANSAC, Lindstrom–Turk): out of scope
  (CGAL build is a separate TODO item).
- Tight Cocone: binaries need an access request from Dey's page.

## Phase 2 — neural methods (WSL)

Runner: `scripts/baselines/run_neural.sh <method> <shape>` → `results/<method>/<shape>.*` + `.log`.
It records wall time, peak RAM (`/usr/bin/time -v`) and peak GPU memory (`nvidia-smi` sampled every 250 ms,
minus the idle baseline). All runs are on the normalised shapes.

### Env `nn_torch2` (shared)
- `scripts/baselines/wsl_env_nn_torch2.sh` + `wsl_env_nn_torch2_extras.sh`.
- Python 3.10, **PyTorch 2.1.2 + CUDA 11.8**: chosen because prebuilt PyG wheels (torch-scatter/sparse/cluster)
  exist for exactly this combination → nothing compiled. GPU visible from WSL (`torch.cuda.is_available() == True`).
- Fixes needed (all recorded in the scripts):
  - `numpy<2` — torch 2.1 is compiled against numpy 1.x; pip pulls numpy 2 otherwise.
  - `setuptools<70` — pytorch-lightning 2.2 imports `pkg_resources`, removed from new setuptools.
  - `torch_geometric==2.5.3` — PyG 2.8 needs `pyg-lib>=0.6` for `voxel_grid`, which has no torch-2.1 wheel.
  - Extras found by scanning each repo's imports: pytorch3d 0.7.5 (official prebuilt wheel py310/cu118/pt210),
    pyhocon, GPUtil, PyMCubes, point_cloud_utils, polyscope, meshio, ipdb, imageio, opencv-python-headless<4.11.

### Env `nn_nksr` — NKSR built from source
- The NKSR wheel index in its README (`nksr.huangjh.tech`) **no longer resolves**; PyPI `nksr` is an empty
  0.0.0 placeholder. So NKSR was **compiled from `package/`** (`scripts/baselines/wsl_build_nksr.sh`):
  torch 2.0.0+cu118, CUDA 11.8 toolkit from conda (`nvidia/label/cuda-11.8.0`, no sudo), `CUDA_HOME=$CONDA_PREFIX`,
  `MAX_JOBS=2`, `TORCH_CUDA_ARCH_LIST=7.5` (GTX 1650 only → shorter build). 51 sources, ~35 min, used ~3 GB swap.
- After the build: `open3d` needed at import time by its helper `pycg`; open3d pulls numpy 2 → re-pin `numpy<2`.
- Run: `scripts/baselines/nksr_run.py` → `nksr.Reconstructor(device)` with the default kitchen-sink ("ks") model,
  `detail_level=1.0`, input xyz + normals, `extract_dual_mesh(mise_iter=1)`.
  (The library downloads the ks checkpoint to its cache itself; the same file is in `NKSR/checkpoints/ks.pth`.)
- Result: OK on all 3 (5–11 s, ≤ 0.6 GB GPU).

### NDC — UNDC on point clouds
- Cython helper built in place: `python setup.py build_ext --inplace` (nn_torch2).
- Official README command for point clouds: `main.py --test_input <pts.ply> --input_type pointcloud --method undc
  --postprocessing --point_num 8192 --grid_size 128` (pretrained `weights/weights_undc_*`). UNDC is the variant that
  accepts point clouds; NDC/NDCx need SDF/voxel grids. Inputs above 8192 points are sub-sampled by the code.
- Result of the first run: meshes OK (56–94 s, peak GPU 2.9–3.9 GB, close to the 4 GB limit), **but in the wrong frame and
  scale**. A bbox check against the GT showed the output is in voxel-grid coordinates (0–128). Also, `main.py` uses
  `normalize=False`, so it expects input already normalised to bbox centre + unit **diagonal** (the repo's own
  normaliser, and the scale of the authors' example files). Ours had unit longest side (diagonal 1.45–1.65), so the
  shapes filled the whole grid, outside the training distribution.
- Fix: `scripts/baselines/ndc_io.py`. `prep` applies the repo's normaliser formula; `post` maps the output back with
  `x = (v/128 - 0.5)·diag + centre` (verified: bbox error < 0.002 on the old outputs). NDC rerun queued.

### PointTriNet
- Pretrained `saved_models/model_state_dict.pth` (in repo). Needed `meshio` (not in our env initially).
- `python src/main_generate_mesh.py saved_models/model_state_dict.pth <pts.ply> --output <prefix>` → `<prefix>_pred_mesh.ply`.
- Result: OK on all 3 (52–155 s, peak GPU up to 3.8 GB).

### PPSurf — dedicated env `pps`
- First attempt in the shared nn_torch2 env: needed `--model.init_args.rec_batch_size 5000` (default 50000 → CUDA OOM)
  and points-only input (the 50NN model was trained without normals). It still printed "No reconstruction", even on
  the repo's own example, so a dedicated env was built.
- `mamba env create -f pps.yml` was **OOM-killed** while solving (6 channels, WSL has 3.6 GB RAM). Instead the same
  package set and version constraints from `pps.yml` were installed via pip (`scripts/baselines/wsl_env_pps.sh`):
  Python 3.11, torch 2.4.1+cu121, torch-cluster, Lightning 2, numpy 1, etc.
- PyG pinned to **2.5.3**: that is what `pyg=2` resolves to on the conda `pyg` channel named in `pps.yml`. PyG 2.8
  needs pyg-lib ≥0.6 for `voxel_grid` (no torch-2.4 wheel) → `ImportError`.
- README example (`datasets/abc_minimal`) on **CPU**: the network now runs through. It fails only at the very end
  because `configs/poco.yaml` sets `precision: 16-mixed`, which Lightning maps to bfloat16 on CPU (numpy cannot
  convert it). On GPU this is fp16, so the real runs are done on GPU (last GPU batch).
- First GPU smoke run (2026-11-30): the prediction finished, then mesh cleanup crashed with
  `'Trimesh' object has no attribute 'remove_degenerate_faces'`. `pps.yml` only says `trimesh>=3.23`, so pip had
  installed trimesh 5.2.2, and that method was removed in trimesh 4. Pinned **`trimesh>=3.23,<4`** (3.23.5) in the env
  and in `wsl_env_pps.sh`. This still satisfies the authors' constraint. See UPSTREAM_ISSUES §8.

### Shape As Points (optimisation-based)
- No pretrained weights needed for the per-shape optimisation mode. Repo config `configs/optim_based/thingi.yaml`
  copied per shape with only `data_path`, `out_dir` and `o3d_show=False` changed (grid 128, 1600 epochs = repo default).
- Result: OK on all 3 (228–274 s, 0.45 GB GPU).

### SIREN (per-shape SDF fit)
- Input: 6-column `.xyz` (points + normals). README uses `--batch_size=250000`, but the dataset length is
  `N // batch_size`, so any batch larger than the point count gives 0 iterations → crash. Batch set to **4096**
  (≤ smallest shape, 6475 pts). Epochs 10000 (README value); a 1000-epoch smoke run was done first.
- Needed `scikit-video` (imported by `dataio.py`).
- **Silent failure found**: `sdf_meshing.py` wraps marching cubes in `try: ... except: pass`; with new scikit-image
  `marching_cubes_lewiner` no longer exists, so the first bunny run wrote an **empty mesh** and looked successful.
  Patched to `marching_cubes` (see patches below) and the runner now marks 0-face meshes as FAIL.
- Output mesh is in SIREN's own [-1,1] frame. `scripts/baselines/siren_io.py` applies the exact inverse of
  `dataio.PointCloud` (mean-centre, uniform min/max scaling with keep_aspect_ratio=True).

### IGR (per-shape)
- Repo `reconstruction/setup.conf` copied per shape with `input_path` → our `.npy` (xyz + normals), html plots off.
  `run.py` prepends `./reconstruction/` to `--conf`, so the per-shape conf is written into that folder.
- `--points_batch`: the default 16384 is larger than fandisk's 6475 points (sampling without replacement) → **4096**.
- Epochs **100000** (repo default); a 5000-epoch smoke run was done first. Mesh resolution **512** (repo default).
- `run.py` ignores `plot_frequency` and extracts a mesh at every checkpoint (every 1000 epochs). That would be about
  100 extractions at 512³ per shape, so `checkpoint_frequency = 100000` (meshes at epoch 0 and 100000 only; training
  unaffected).
- Output goes to `IGR/exps/` (not `IGR/code/exps/`); the first runner looked in the wrong place.
- Needed the `marching_cubes_lewiner` patch. Smoke run (5000 epochs): fandisk and cup34 meshes OK, in the input frame
  (bbox offset 0.004).

### NeurCADRecon (per-shape, CAD-oriented)
- Needed `torchinfo`, `numba`, `tensorboardX`.
- **Run without a ground-truth mesh**: when a GT mesh is present, the repo keeps the iteration with the lowest
  Chamfer distance *to the GT*, i.e. it uses the answer to select its output. That is unfair against a method that
  never sees the GT, so `--mesh_dir` points to an empty folder and `--output_any` saves meshes; the **final**
  iteration is taken.
- **Repo bug**: in that no-GT path `euler_num` is never assigned, so saving every mesh raised `NameError`, which the
  repo catches and prints as "Could not generate mesh". This cost two full ~43-min runs. Patched by initialising
  `euler_num = -1` (only used in the output filename).
- ~43 min per shape (≈ 5000 iterations) on the GTX 1650, peak GPU 3.0–3.9 GB.
- **Second repo bug (silent):** with meshes finally written, the frame check showed them about 100–160× too large.
  `utils.implicit2mesh` switched to PyMCubes, which returns vertices in grid-index units, but never multiplies by
  `cell_width` (the old skimage call it replaced had `spacing=cell_width`). Patched to
  `verts * cell_width + origin`. After the fix the bbox offset is 0.001–0.005 on all 3 shapes. See UPSTREAM_ISSUES §1b.

### Points2Surf (pretrained, feed-forward)
- Dataset folder built in its expected layout (`04_pts/<s>.xyz(.npy)`, `03_meshes/`, `testset.txt`) from our
  points (xyz only; the vanilla model does not use normals).
- Settings taken from the repo's own `experiments/eval_p2s_vanilla.sh`: checkpoint `--modelpostfix _model_149.pth`
  (missing this first → "file not found"), grid 256, epsilon 3, certainty 13, sigma 5. Batch 501 → 100 (GPU memory).
- Needed three API-drift patches (numpy aliases, scipy `n_jobs`, scikit-image marching cubes; see below).
- ~11 min of network inference for fandisk (CPU kd-tree patch queries dominate).

### POCO (pretrained, feed-forward)
- Pretrained `ABC_3k_FKAConv_InterpAttentionKHeadsNet_None` (trained on Points2Surf-style ABC data),
  `FamousTestNoiseFree` loader on our dataset folder, `--gen_resolution_global 256`.
- README offers two commands for ABC/Famous. The default keeps only 3000 input points. The second
  (`--manifold_points -1 --gen_subsample_manifold 3000 --gen_subsample_manifold_iter 10`) uses ALL points via
  10 random 3k subsets. **The all-points variant is used**: our clouds have 6.5k–35k points, and our method uses all of
  them. The first runs (default command) are superseded.
  `generate.py` writes next to the config, so the model folder is copied to a work dir per run.
- Needed PyG 2.5 compatibility patches (see below). Fandisk: OK, 60 s, 3.9 GB GPU.

### Neural-Pull
- Original code is TensorFlow 1 (needs CUDA 10 / Python ≤3.7). The authors' official **PyTorch port**
  (`NeuralPull-Pytorch`, commit f4645aa) is used instead; repo conf `confs/npull.conf` unchanged
  (40000 iterations, batch 5000). Input: points only.

### VoroMesh — deferred
- Needs the CGAL-based `VoroMeshUtils` extension and a GT mesh for its pipeline → waits for the CGAL build.

### ConvONet (pretrained, feed-forward)
- The repo's `environment.yaml` pins Python 3.6 / torch 1.4. Instead its CPU extensions were built into nn_torch2
  (`scripts/baselines/wsl_build_convonet.sh`). The shipped `kdtree.c` had to be regenerated from `kdtree.pyx` (old
  Cython output does not compile on Python 3.10).
- Inference: `scripts/baselines/convonet_run.py`. It uses the repo's own config / model / checkpoint / `Generator3D`
  calls (as in `generate.py`), with the object-level **ShapeNet 3-plane** pretrained model.
  - 3000 input points (the model's `pointcloud_n`), sampled with a fixed seed.
  - No added noise: the config's 0.005 noise is the paper's noisy benchmark, and our inputs are exact.
  - Extraction as configured: MISE 32 → 128³, threshold 0.2.
- Our normalisation (centred, longest side 1) is the ShapeNet convention this model expects; the output bbox
  matches the GT within 0.013.
- Result: OK on all 3 (5–8 s, 0.24 GB GPU).

### Frame check (all methods)
- Every output's bounding box is compared with the GT. NDC (grid coordinates) and SIREN (own [-1,1] frame) were
  wrong and are now mapped back. ConvONet, POCO, NKSR, SAP and PointTriNet match within 0.016.

### Point2CAD (+ ParseNet segmentation) — env `p2c`
- Authors' route is Docker or building PyMesh from source with apt packages. There is no Docker and no sudo here.
  `scripts/baselines/wsl_env_p2c.sh` instead uses Python 3.7 (as in their Dockerfile) and **PyMesh's official prebuilt
  wheel `pymesh2-0.3-cp37`** (GitHub release v0.3, not the commit 384ba882 they build), gmp/mpfr from conda-forge,
  torch 1.13.1+cu117, and their `build/requirements.txt`. ParseNet's `src/` also needs lapsolver, lap, h5py,
  transforms3d and ipdb (found with `check_imports.py`).
- Pipeline (`run_neural.sh point2cad`, glue `scripts/baselines/p2c_io.py`):
  - 10k-point random subsample (seed 0), the ABC/ParseNet setting.
  - Point2CAD's `generate_segmentation.py`, run against the ParseNet code with the bundled
    `parsenet_no_normals.pth`. This is the README demo; the with-normals path in that script cannot work (see
    UPSTREAM_ISSUES).
  - Labels attached to the original coordinates.
  - `python -m point2cad.main` with defaults (seed 2023).
  - The clipped mesh is mapped back from Point2CAD's PCA frame with its own functions.
- Output = clipped surface patches; Point2CAD does not produce a watertight mesh.
- Four fixes to `generate_segmentation.py` (UPSTREAM_ISSUES §11). ParseNet hard-codes CUDA, so segmentation needs
  the GPU (last GPU batch).
- First GPU run aborted (rc 134): `Could not load library libcudnn_cnn_infer.so.8 ... libcuda.so: cannot open`.
  cuDNN 8 dlopens the **unversioned** `libcuda.so`, which on WSL exists only in `/usr/lib/wsl/lib`; the ld cache only
  lists `libcuda.so.1`. Fix: the runner puts `/usr/lib/wsl/lib` on `LD_LIBRARY_PATH` for this env.
- Second run: `point2cad.main` defaults to `--max_parallel_surfaces 4`, i.e. 4 worker processes, each with its own
  CUDA context. On the 3.6 GB WSL VM this used 6.9 GB of swap and made no progress for 20 min. Killed and re-run with
  **`--max_parallel_surfaces 1`**: same fitting, only sequential. That run took 4–5.5 min per shape.
- Frame check: median mesh↔points distance is 0.3–1.2 % of the bbox diagonal, so the back-transform is right. The
  bbox is up to ~0.1 larger than the points because Point2CAD extends its fitted surfaces before clipping them.
  That is the method's behaviour, not a frame error.

### DSE Meshing — env `dse` (TensorFlow 1.15)
- `scripts/baselines/wsl_env_dse.sh`:
  - Python 3.7, tensorflow-gpu 1.15.5 (PyPI), CUDA 10.0 + cuDNN 7.6 (conda-forge, no sudo). The GTX 1650 driver
    runs the CUDA 10.0 runtime and `tf.test.is_gpu_available()` is True.
  - numpy<1.19, scikit-learn (imported but not in the README).
  - C++ `triangle_selection/postprocess` built with cmake (annoy submodule).
- Pipeline = README/run.sh 4 stages unchanged, with the pretrained classifier + logmap models. Each stage processes all
  `.xyz` in a hard-coded `data/test_data/` (which holds the authors' squirrel example), so every run uses a private copy
  of the code with `pretrained_models` symlinked and only our shape.
- Scale: no global normalisation needed (`RESIZE=True` normalises each local patch, as in training); `select.py`
  scales the output back itself. The output vertices are exactly the input points (bbox offset 0.0).
- Fixes (UPSTREAM_ISSUES §12):
  - Hard-coded 10,000-point arrays → `n_points`.
  - `Pool(64)` → `min(64, cpu_count)`.
  - `select.py` shadows the stdlib `select` module → run via `runpy`.
- Result: fandisk OK (92 s, 12,939 faces; not watertight, as expected for this kind of method).

### Neural Mesh Simplification (unofficial) — env `nms`
- README install exactly (`scripts/baselines/wsl_env_nms.sh`): Python 3.12, torch 2.4.0+cu121, PyG 2.5.3 + scatter /
  sparse / cluster, `requirements.txt`, `pip install -e .`.
- `examples/data/` (where the README says to drop `.obj` meshes) does not exist in the repo; created it with our
  fandisk GT mesh.
- Smoke test: `examples/example.py` runs end to end (fandisk 12,946 → 3,934 faces). **No pretrained weights exist**:
  the model is untrained, so this output is meaningless. Using it as a baseline needs training
  (`scripts/train.py`); that decision is open.

## Patches applied to third-party code

All are mechanical API-compatibility changes for current library versions; none change an algorithm or a
parameter. Each was confirmed by the error message it fixes.

| Repo | File | Change | Why |
|---|---|---|---|
| IGR | `code/utils/plots.py` | `measure.marching_cubes_lewiner(` → `measure.marching_cubes(` | removed in scikit-image ≥0.19; same algorithm (Lewiner is the default method) and same return values |
| SIREN | `sdf_meshing.py` | same | same; failure was silently swallowed → empty mesh |
| Points2Surf | `source/sdf.py` | same | same |
| Points2Surf, POCO | all `.py` | `np.int`/`np.float`/`np.bool` → `int`/`float`/`bool` | aliases removed in numpy 1.24; they were exactly the builtins |
| Points2Surf | `source/sdf.py`, `source/base/point_cloud.py`, `source/base/evaluation.py` | `cKDTree.query(..., n_jobs=)` → `workers=` | keyword renamed in SciPy 1.6, removed in 1.9 |
| POCO | `lightconvpoint/datasets/dataset.py`, `lightconvpoint/utils/transforms.py` | `data.keys` → `data.keys()` | became a method in PyG 2.4 |
| POCO | `lightconvpoint/spatial/sampling/sampling_quantized.py` | `torch.zeros(n)` → `torch.zeros(n, device=data.pos.device)` | new PyG `voxel_grid` concatenates pos and batch → device mismatch |
| ConvONet | `src/config.py`, `src/data/core.py` | `yaml.load(f)` → `yaml.load(f, Loader=yaml.FullLoader)` | PyYAML 6 requires a Loader |
| ConvONet | `src/utils/{binvox_rw,voxels}.py`, `src/utils/libmesh/inside_mesh.py` | numpy aliases → builtins | numpy 1.24 |
| ConvONet | `src/utils/libkdtree/pykdtree/kdtree.c` | regenerated from the repo's `kdtree.pyx` with Cython 0.29 | shipped generated C does not compile on Python 3.10 |
| Point2CAD | `point2cad/generate_segmentation.py` | add `import torch`; import `rotation_matrix_a_to_b` from `src.fitting_utils`; `torch.load(..., map_location=device)` | repo bugs (UPSTREAM_ISSUES §11) |
| DSE Meshing | `logmap_alignment/align_patches.py` | hard-coded `10000` → `n_points`; `Pool(64)` → `Pool(min(64, os.cpu_count()))` | repo bugs (UPSTREAM_ISSUES §12) |
| NeurCADRecon | `surface_reconstruction/train_surface_reconstruction.py` | add `euler_num = -1` before the GT check | repo bug: undefined when no GT mesh is given |
| NeurCADRecon | `utils/utils.py` `implicit2mesh` | `verts + origin` → `verts * cell_width + origin` | repo bug: PyMCubes vertices are grid indices → mesh in wrong frame (UPSTREAM_ISSUES §1b) |
| PPSurf (env, not code) | `pps` env | `trimesh>=3.23,<4` | trimesh 4 removed `remove_degenerate_faces` / `remove_duplicate_faces` (UPSTREAM_ISSUES §8) |

## Measurement caveat (time / memory)
- From 18:20 on 2026-11-30, environment builds and CPU-only test runs were done **in parallel** with the GPU batches
  to save time. `peakGPU` is sampled for the whole card and wall time suffers from CPU contention, so **time and
  memory numbers from these runs are not clean**. Mesh outputs are unaffected. For the final comparison table, the
  time/memory figures must come from a separate run of each method on an otherwise idle machine.

## Runner safety checks
- `run_batch.sh` copies `run_neural.sh` to `/tmp` before running, so editing the runner during a batch cannot
  corrupt the running copy (this happened once).
- A run counts as **OK only if the output mesh has > 0 faces** (added after the SIREN empty-mesh case).
  All earlier outputs were re-checked: every other result is non-empty.
- Before each run the old `results/<method>/<shape>.ply|obj` is deleted, so a mesh from an earlier run can never pass
  as this run's output.
- **Hard timeout per run** (`timeout -k 60`): smoke mode 1 h by default; paper settings unlimited unless `RUN_TIMEOUT`
  is set. A killed run is reported as `FAIL...(TIMEOUT <s>)` and the batch continues.
- `PYTHONUNBUFFERED=1`, so logs show live progress. Before this, IGR's log stayed empty for 40 min while it was working.
- `scripts/baselines/check_outputs.py`: faces + (bbox offset / bbox diagonal) of every output against the input
  points. Run it on every result; it caught the NeurCADRecon frame bug after the runs had already been marked "OK".
- `scripts/baselines/watchdog.sh` (run alongside the batches). It prints a line on:
  - every new result;
  - **STALL**: all python processes < 5 % CPU (measured over the last interval, not the lifetime average) and GPU
    < 5 % for 10 min;
  - **MEMORY**: swap > 4 GB (the Point2CAD case, where the GPU still showed 100 %);
  - **NOPROGRESS**: log unchanged for 20 min;
  - **IDLE**: all batches have ended.

  Laptop AC/battery changes were watched from the Windows side.
- **Laptop on battery** = GPU power-capped (720 MHz, ~20 W instead of up to 1785 MHz), making runs ~3× slower (IGR
  fandisk smoke 44 min). The battery also drained ~1.5 %/min. Long runs must be on AC.

## Smoke verification (2026-11-30 / 12-01): does every pipeline run end to end?
- Goal: check that each method runs and produces a sane mesh in the input frame, **not** to produce final numbers.
  `SMOKE=1` (env var for `run_batch.sh` / `run_neural.sh`) shortens only the per-shape optimisation methods:

  | Method | Smoke | Paper / repo default (used when `SMOKE` is unset) |
  |---|---|---|
  | SIREN | 1000 epochs | 10000 |
  | IGR | 5000 epochs | 100000 |
  | Neural-Pull | 5000 iterations | 40000 |
  | NeurCADRecon | 1000 iterations | 10000 |

  Every other method runs with exactly the same settings in both modes. Status lines carry `(smoke)`.
- Results and status per method: see `other_approaches/TESTING_STATUS.md`.
