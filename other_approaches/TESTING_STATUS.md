# Testing status: which comparison methods run (as of 2026-12-01 03:45)

Purpose of this round: confirm that **every method runs end to end on this laptop and produces a sane mesh in the input
frame**. These are **not** the final numbers: the per-shape optimisation methods ran with shortened schedules (smoke
mode, below), and time/memory figures are not clean (see "Measurement caveat" in `SETUP_LOG.md`).

Details of every setup decision, env and fix are in `SETUP_LOG.md`. Bugs found in third-party repos are in
`UPSTREAM_ISSUES.md`, with diffs in `upstream_patches/`.

## How a result is judged
1. The runner marks a run **OK** only if the exit code is 0 **and** the output mesh has > 0 faces.
2. `scripts/baselines/check_outputs.py` computes **offset** = max |mesh bbox − input-points bbox| / input bbox diagonal.
   ≈ 0 means the mesh is in the input frame at the right scale. This check caught NDC, SIREN and NeurCADRecon
   writing meshes in their own frames.
3. Test shapes: `fandisk` (CAD), `cup34` (CAD-like), `bunny` (freeform), from `test_data/normalized/`.

## How to run
```
# WSL, from the repo root. Paper / repo-default settings (final runs):
bash scripts/baselines/run_batch.sh "<method ...>" "fandisk cup34 bunny"
# Smoke mode (shortened per-shape optimisation, 1 h hard timeout per run):
SMOKE=1 bash scripts/baselines/run_batch.sh "<method ...>" "fandisk cup34 bunny"
# Checks:
python scripts/baselines/check_outputs.py [method ...]
bash scripts/baselines/watchdog.sh 120 10      # alongside a batch: results / stalls / swap / no-progress
```
Classical methods: `python scripts/baselines/run_classical.py <method|all> <shape>` (Windows `thesis_env`), plus the
exes described in `SETUP_LOG.md` Phase 1.

## Smoke vs paper settings
Only these four methods differ between the modes; every other method below already ran with its final settings.

| Method | Smoke (this round) | Paper / repo default (`SMOKE` unset) |
|---|---|---|
| SIREN | 1000 epochs | 10000 |
| IGR | 5000 epochs | 100000 (~13–15 h per shape here) |
| Neural-Pull | 5000 iterations | 40000 (~70 min per shape) |
| NeurCADRecon | 1000 iterations | 10000 |

## Results: neural methods (WSL, GTX 1650 4 GB)

| Method | Env | Mode | fandisk | cup34 | bunny | offset | Notes |
|---|---|---|---|---|---|---|---|
| NKSR | nn_nksr | final | OK 45k | OK 105k | OK 249k | ≤0.002 | built from source (wheel index dead) |
| PointTriNet | nn_torch2 | final | OK 13k | OK 19k | OK 69k | 0.000 | |
| Shape As Points (optim) | nn_torch2 | final | OK 60k | OK 125k | OK 64k | ≤0.002 | |
| ConvONet (ShapeNet 3-plane) | nn_torch2 | final | OK 70k | OK 137k | OK 103k | ≤0.008 | |
| Points2Surf | nn_torch2 | final | OK 87k | OK 185k | OK 114k | ≤0.004 | |
| POCO (all points, 10×3k) | nn_torch2 | final | OK 343k | OK 863k | OK 445k | ≤0.004 | |
| NDC / UNDC | nn_torch2 | final | OK 40k | OK 63k | OK 44k | ≤0.002 | frame mapped back (`ndc_io.py`) |
| DSE Meshing | dse (TF 1.15) | final | OK 13k | OK 19k | OK 70k | 0.000 | vertices = input points |
| Point2CAD (+ParseNet) | p2c | final | OK 33k | OK 51k | OK 44k | 0.05–0.09* | `--max_parallel_surfaces 1` |
| PPSurf (50nn) | pps | final | OK 347k | OK† 680k | OK† 455k | ≤0.005 | trimesh<4; 17–33 min per shape |
| SIREN | nn_torch2 | **smoke** | OK 1.5M | OK 2.6M | OK 1.6M | ≤0.018 | frame mapped back (`siren_io.py`) |
| IGR | nn_torch2 | **smoke** | OK 231k | OK 464k | OK 313k | ≤0.002 | |
| Neural-Pull (PyTorch port) | nn_torch2 | **smoke** | OK 424k | OK 616k | OK 432k | ≤0.002 | |
| NeurCADRecon (no GT) | nn_torch2 | **smoke** | OK 1.2M | OK 855k | OK 778k | ≤0.005 | 2 repo bugs patched (§1, §1b) |

Numbers are face counts.

\* **Point2CAD offset:** the median mesh↔points distance is 0.3–1.2 % of the bbox diagonal, so the frame is right.
The larger bbox comes from fitted surfaces that extend past the points after clipping. That is the method's
behaviour, to be judged in the real evaluation.

† **PPSurf cup34/bunny:** the prediction completed and the meshes are valid, but the runner's copy step failed (the
mesh sits in a directory named `<in>.ply/`), so `summary.txt` says FAIL. The runner is fixed (`find -type f`). These
two meshes were copied from the work dir by hand and checked (offset 0.0008 / 0.0014). **PPSurf fandisk** was
then re-run with the fixed runner and passed end to end (`OK(smoke) ppsurf fandisk ... faces=346576`, 03:39). PPSurf
has no iteration setting, so "smoke" in that line only means the run was made in smoke mode; its settings are final.

## Results: classical methods (all final settings)

| Method | fandisk | cup34 | bunny | offset |
|---|---|---|---|---|
| Screened Poisson (official exe, depth 9, untrimmed) | OK | OK | OK | ≤0.002 |
| Poisson (Open3D) / SPSR (pymeshlab) | OK | OK | OK | ≤0.002 |
| Ball pivoting (Open3D / pymeshlab) | OK | OK | OK | 0.000 |
| Alpha shape (Open3D) | OK | OK | OK | 0.000 |
| RIMLS / APSS (pymeshlab) | OK | OK | OK | ≤0.007 |
| Power Crust (built from source) | OK 111k | OK 189k | OK 630k | 0.000 |
| PolyFit (RANSAC planes → official wheel) | OK 780 | OK 942 | **not run** | ≤0.025 |
| Simplification: QEM (pymeshlab), vertex clustering (Open3D), isotropic remesh (pymeshlab), Instant Meshes (exe) | OK | OK | OK | ≤0.004 |

PolyFit on bunny was stopped after more than 11 min: a curved shape produces 100 planes and a huge integer program.
PolyFit is only meaningful for piecewise-planar shapes.

## Not runnable / not run yet
| Method | Status | Blocker / next step |
|---|---|---|
| VoroMesh | deferred | needs the CGAL-based `VoroMeshUtils`. CGAL 6.2.1 is now set up on Windows (separate session) |
| CGAL methods (Advancing Front, Scale-Space, BallMerge, VSA, RANSAC, Lindstrom–Turk) | deferred | same CGAL setup; wrappers not written yet |
| Neural Mesh Simplification (unofficial) | runs, **untrained** | no pretrained weights exist; needs training (`scripts/train.py`). Your decision |
| Delaunay Sculpting (`sculpt.exe`) | manual only | GUI-only 2015 binary; not automated |
| Tight Cocone | not available | binaries need an access request from the author |
| Probabilistic Quadrics | skipped | header-only library, no executable; QEM covers it |

## Before the final comparison
1. Re-run SIREN, IGR, Neural-Pull and NeurCADRecon **without** `SMOKE` (paper settings). IGR alone is ~13–15 h per
   shape here.
2. Re-run every method **alone on an idle machine, on AC power** for clean time and memory numbers. On battery the GPU
   is held to ~720 MHz.
3. Run `check_outputs.py` on all outputs again.
