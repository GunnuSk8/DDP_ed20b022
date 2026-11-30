#!/usr/bin/env bash
# Run one neural baseline on one normalised shape, inside WSL.
# Usage: bash run_neural.sh <method> <shape>
# Writes results/<method>/<shape>.* and prints:  OK|FAIL <method> <shape> time=..s peakRAM=..MB peakGPU=..MB
# Full log: results/<method>/<shape>.log
set -u
REPO="$(cd "$(dirname "$0")/../.." && pwd)"
OA="$REPO/other_approaches/reconstruction"
DATA="$REPO/test_data/normalized"
METHOD="$1"; SHAPE="$2"
OUT="$REPO/results/$METHOD"; mkdir -p "$OUT"
LOG="$OUT/$SHAPE.log"
WORK="/tmp/nn_work/$METHOD/$SHAPE"; rm -rf "$WORK"; mkdir -p "$WORK"
source ~/miniforge3/etc/profile.d/conda.sh

case "$METHOD" in
  nksr) conda activate nn_nksr ;;
  ppsurf) conda activate pps ;;   # dedicated env (wsl_env_pps.sh); fails in the shared env
  point2cad) conda activate p2c; export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:/usr/lib/wsl/lib:${LD_LIBRARY_PATH:-}" ;;   # cuDNN 8 dlopens unversioned libcuda.so; on WSL it exists only in /usr/lib/wsl/lib
  dse) conda activate dse; export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}" ;;   # TF 1.15 + CUDA 10.0
  points2surf|poco|sap_optim|igr|siren|neurcadrecon|pointtrinet|ndc_undc|voromesh|nms|neuralpull|convonet) conda activate nn_torch2 ;;
  *) echo "unknown method $METHOD"; exit 2 ;;
esac

make_p2s_dataset() {
  # Points2Surf/POCO dataset layout: <root>/famous_noisefree/{04_pts/<s>.xyz(.npy), 03_meshes/<s>.ply, testset.txt}
  local d="$WORK/ds/famous_noisefree"
  mkdir -p "$d/04_pts" "$d/03_meshes"
  cut -d' ' -f1-3 "$DATA/${SHAPE}_pts.xyz" > "$d/04_pts/$SHAPE.xyz"
  python -c "import numpy as np,sys; np.save(sys.argv[2], np.load(sys.argv[1])[:, :3].astype(np.float32))" \
    "$DATA/${SHAPE}_pts.npy" "$d/04_pts/$SHAPE.xyz.npy"
  cp "$DATA/${SHAPE}_gt.ply" "$d/03_meshes/$SHAPE.ply"   # only used by the repos' own eval reports
  echo "$SHAPE" > "$d/testset.txt"
}

run_method() {
  # SMOKE=1 (env var): reduced iterations for per-shape optimisation methods, ONLY to verify that a pipeline runs.
  # Default (unset) = repo/paper settings, to be used for the actual comparison.
  if [ "${SMOKE:-0}" = 1 ]; then SIREN_EP=1000; IGR_EP=5000; NP_IT=5000; NCR_IT=1000
  else SIREN_EP=10000; IGR_EP=100000; NP_IT=40000; NCR_IT=10000; fi
  case "$METHOD" in
    ppsurf)
      cd "$OA/neural_feedforward/PPSurf"
      # rec_batch_size lowered 50000 -> 5000 (query points per batch) to fit the 4 GB GPU; does not change the result
      # PPSurf 50nn was trained WITHOUT normals: a 6-column .xyz makes it use them as features -> empty output.
      # Use the PLY (trimesh loads vertices only = xyz).
      # -type f: PPSurf writes <in>.ply/<in>.ply.ply, i.e. a DIRECTORY named *.ply holding the mesh
      python pps.py rec "$DATA/${SHAPE}_pts.ply" "$WORK/" --model.init_args.rec_batch_size 5000 &&
      cp "$(find "$WORK" -type f -name '*.ply' | head -1)" "$OUT/$SHAPE.ply" ;;
    nksr)
      python "$REPO/scripts/baselines/nksr_run.py" "$DATA/${SHAPE}_pts.npy" "$OUT/$SHAPE.ply" \
        "$OA/neural_feedforward/NKSR/checkpoints/ks.pth" ;;
    pointtrinet)
      # pretrained weights shipped in the repo; input = points only
      cd "$OA/neural_triangulation/PointTriNet"
      python src/main_generate_mesh.py saved_models/model_state_dict.pth "$DATA/${SHAPE}_pts.ply" --output "$WORK/out" &&
      cp "$WORK/out_pred_mesh.ply" "$OUT/$SHAPE.ply" ;;
    ndc_undc)
      # UNDC (unsigned NDC) is the NDC variant that takes a point cloud; official command from README,
      # grid 128 / 8192 points like their tshirt example; points are sub-sampled to point_num.
      # Input is first normalised exactly like the repo's own normaliser (bbox centre, unit DIAGONAL; their examples
      # are scaled this way) and the grid-coordinate output is mapped back to our frame: scripts/baselines/ndc_io.py.
      cd "$OA/sharp_cad/NDC"
      python "$REPO/scripts/baselines/ndc_io.py" prep "$DATA/${SHAPE}_pts.ply" "$WORK/in.ply" "$WORK/frame.npy" &&
      python main.py --test_input "$WORK/in.ply" --input_type pointcloud --method undc --postprocessing \
        --point_num 8192 --grid_size 128 --sample_dir "$WORK" &&
      python "$REPO/scripts/baselines/ndc_io.py" post "$WORK/quicktest_undc_pointcloud.obj" "$OUT/$SHAPE.obj" "$WORK/frame.npy" 128 ;;
    sap_optim)
      # Shape As Points, optimisation-based (per-shape, no pretrained weights). Repo config
      # configs/optim_based/thingi.yaml with data_path/out_dir replaced; grid 128, 1600 epochs (repo default).
      cd "$OA/neural_feedforward/ShapeAsPoints"
      python - "$DATA/${SHAPE}_pts.ply" "$WORK/sap" "$WORK/cfg.yaml" <<'PY'
import sys, yaml
cfg = yaml.safe_load(open('configs/optim_based/thingi.yaml'))
cfg['data']['data_path'] = sys.argv[1]
cfg['train']['out_dir'] = sys.argv[2]
cfg['train']['o3d_show'] = False
yaml.safe_dump(cfg, open(sys.argv[3], 'w'))
PY
      python optim.py "$WORK/cfg.yaml" &&
      cp "$(ls "$WORK"/sap/vis/mesh/*.ply | sort | tail -1)" "$OUT/$SHAPE.ply" ;;
    siren)
      # SIREN SDF fit (per shape). Input = x y z nx ny nz (.xyz). README uses batch 250000 (needs a big GPU);
      # batch must be <= number of points (dataset length = N // batch), so 4096 for all test shapes. Epochs 10000 = README value.
      # Output is in SIREN's [-1,1] frame; siren_io.py maps it back to the input frame (exact inverse of dataio.PointCloud).
      cd "$OA/neural_per_shape/SIREN"
      python experiment_scripts/train_sdf.py --model_type=sine --point_cloud_path="$DATA/${SHAPE}_pts.xyz" \
        --batch_size=4096 --num_epochs=$SIREN_EP --epochs_til_ckpt=$SIREN_EP --steps_til_summary=1000000 \
        --logging_root="$WORK/logs" --experiment_name=sdf &&
      python experiment_scripts/test_sdf.py --checkpoint_path="$WORK/logs/sdf/checkpoints/model_final.pth" \
        --experiment_name=test --logging_root="$WORK/logs" --resolution=512 &&
      python "$REPO/scripts/baselines/siren_io.py" "$DATA/${SHAPE}_pts.xyz" "$WORK/logs/test/test.ply" "$OUT/$SHAPE.ply" ;;
    igr)
      # IGR (per shape). Repo conf with input_path replaced and html plots off; 100000 epochs = repo default;
      # mesh extracted at the repo default resolution 512. run.py ignores plot_frequency and extracts a mesh at every
      # checkpoint (checkpoint_frequency, default 1000), so checkpoint_frequency = 100000 -> meshes only at epoch 0
      # and the final epoch (does not affect training). The final-epoch mesh is used.
      cd "$OA/neural_per_shape/IGR/code"
      rm -rf "../exps/igr_$SHAPE"
      sed -e "s#input_path = .*#input_path = $DATA/${SHAPE}_pts.npy#" \
          -e "s#checkpoint_frequency = .*#checkpoint_frequency = $IGR_EP#" -e "s#save_html = True#save_html = False#" \
          reconstruction/setup.conf > "reconstruction/igr_$SHAPE.conf"
      # run.py joins './reconstruction/' + --conf, so the per-shape conf is written into that folder.
      # Experiments are written to IGR/exps/ (home_dir = ..), not IGR/code/exps/.
      python reconstruction/run.py --conf "igr_$SHAPE.conf" --expname "igr_$SHAPE" --nepoch $IGR_EP --gpu 0 \
        --points_batch 4096 &&
      cp ../exps/igr_$SHAPE/*/plots/igr_${IGR_EP}_igr_$SHAPE.ply "$OUT/$SHAPE.ply" ;;
    neurcadrecon)
      # NeurCADRecon (per shape). Run WITHOUT a ground-truth mesh: with GT present the repo keeps only the
      # iteration with the best Chamfer distance to the GT (uses the answer to pick the result).
      # --output_any saves a mesh every 500 iterations; the final one is taken. Defaults otherwise.
      mkdir -p "$WORK/input" "$WORK/no_gt"
      cp "$DATA/${SHAPE}_pts.ply" "$WORK/input/$SHAPE.ply"
      cd "$OA/sharp_cad/NeurCADRecon/surface_reconstruction"
      python train_surface_reconstruction.py --data_path "$WORK/input/$SHAPE.ply" --mesh_dir "$WORK/no_gt" \
        --logdir "$WORK/log" --output_any --n_samples $NCR_IT &&   # n_samples = iterations (default 10000)
      cp "$(ls "$WORK"/log/$SHAPE/result_meshes/*.ply | sort -t_ -k3 -n | tail -1)" "$OUT/$SHAPE.ply" ;;
    points2surf)
      # Points2Surf vanilla model (pretrained, points only). Its full_eval.py pipeline with the repo's
      # eval_p2s_vanilla.sh settings (checkpoint _model_149, sigma 5, certainty 13, epsilon 3, batch 100), grid 256 ("quality like in the paper").
      make_p2s_dataset
      cd "$OA/neural_feedforward/Points2Surf"
      python full_eval.py --indir "$WORK/ds/famous_noisefree" --outdir "$WORK/out" --dataset testset.txt \
        --query_grid_resolution 256 --models p2s_vanilla --modelpostfix _model_149.pth --modeldir models --batchSize 100 --workers 4 \
        --cache_capacity 5 --epsilon 3 --certainty_threshold 13 --sigma 5 &&
      cp "$(find "$WORK/out" -path "*rec/mesh/*" -name "$SHAPE.ply" | head -1)" "$OUT/$SHAPE.ply" ;;
    poco)
      # POCO, pretrained ABC_3k model (trained on point2surf-style ABC data), README command for the
      # Famous/ABC test sets, ALL-POINTS variant (README 2nd command: --manifold_points -1, random 3k subsets x10
      # aggregated; the default command keeps only 3000 points), FamousTestNoiseFree loader, resolution 256.
      make_p2s_dataset
      # generate.py always writes next to the config file, so the model folder is copied into $WORK.
      cp -r "$OA/neural_feedforward/POCO/ABC_3k_FKAConv_InterpAttentionKHeadsNet_None" "$WORK/model"
      cd "$OA/neural_feedforward/POCO"
      python generate.py --config "$WORK/model/config.yaml" \
        --dataset_name FamousTestNoiseFree --dataset_root "$WORK/ds" --gen_resolution_global 256 \
        --manifold_points -1 --gen_subsample_manifold 3000 --gen_subsample_manifold_iter 10 --gen_descriptor gen_sub3k_iter10 &&
      cp "$(find "$WORK/model" -path '*meshes*' -name "$SHAPE*.ply" | head -1)" "$OUT/$SHAPE.ply" ;;
    neuralpull)
      # Neural-Pull, authors' official PyTorch port (NeuralPull-Pytorch) instead of the original TF1 code.
      # Repo conf confs/npull.conf unchanged (40000 iterations, batch 5000); input = points (.ply).
      cd "$OA/neural_per_shape/NeuralPull_Pytorch"
      cp "$DATA/${SHAPE}_pts.ply" "data/np_$SHAPE.ply"
      rm -rf "outs/np_$SHAPE"
      sed "s#maxiter = .*#maxiter = $NP_IT#" confs/npull.conf > "$WORK/npull.conf"   # 40000 = repo value
      python run.py --gpu 0 --conf "$WORK/npull.conf" --dataname "np_$SHAPE" --dir "np_$SHAPE" &&
      cp "$(ls outs/np_$SHAPE/outputs/*.ply | sort | tail -1)" "$OUT/$SHAPE.ply" ;;
    convonet)
      # ConvONet, pretrained object-level ShapeNet 3-plane model; see scripts/baselines/convonet_run.py for settings.
      cd "$OA/neural_feedforward/ConvONet"
      python "$REPO/scripts/baselines/convonet_run.py" "$DATA/${SHAPE}_pts.npy" "$OUT/$SHAPE.ply" ;;
    point2cad)
      # Point2CAD = ParseNet segmentation + Point2CAD surface fitting/topology (README pipeline). Steps:
      # 10k-point subsample (ABC/ParseNet setting) -> Point2CAD's generate_segmentation.py run against the ParseNet
      # repo code with the bundled parsenet_no_normals.pth (the README demo; its with-normals path is broken) ->
      # labels on original coords -> main.py defaults (seed 2023) -> clipped mesh mapped back to our frame.
      # Glue: scripts/baselines/p2c_io.py. Output = clipped surface patches (Point2CAD does not output a watertight mesh).
      P2C="$OA/segment_based/Point2CAD/point2cad"; PN="$OA/segment_based/ParseNet"
      cd "$P2C"
      python "$REPO/scripts/baselines/p2c_io.py" prep "$DATA/${SHAPE}_pts.npy" "$WORK/sub.xyz" "$WORK/sub.npy" &&
      PYTHONPATH="$PN" python generate_segmentation.py --path_in "$WORK/sub.xyz" &&
      python "$REPO/scripts/baselines/p2c_io.py" label "$WORK/sub.npy" "$WORK/sub_prediction.xyzc" "$WORK/sub.xyzc" &&
      cd .. &&   # README: main is run as a module from the repo root (python -m point2cad.main)
      # --max_parallel_surfaces 1: default 4 spawns 4 CUDA worker processes -> swap thrash on the 3.6 GB WSL VM
      # (observed: 6.9 GB swap, no progress for 20 min). Only the scheduling changes, not the fitting.
      python -m point2cad.main --path_in "$WORK/sub.xyzc" --path_out "$WORK/out" --max_parallel_surfaces 1 &&
      python "$REPO/scripts/baselines/p2c_io.py" post "$WORK/sub.npy" "$WORK/out/clipped/mesh.ply" "$OUT/$SHAPE.ply" ;;
    dse)
      # DSE Meshing, pretrained classifier + logmap networks; the README/run.sh 4-stage pipeline unchanged.
      # Every stage processes ALL .xyz in <repo>/data/test_data (hard-coded, contains the authors' squirrel example),
      # so each run uses a private copy of the code dirs with data/pretrained_models symlinked and only our shape.
      # No global normalisation needed: RESIZE=True normalises every local patch (as in training); select.py scales
      # back to the input frame itself.
      D="$OA/neural_triangulation/DSE_Meshing"; C="$WORK/dse"
      mkdir -p "$C/data/test_data" &&
      cp -r "$D/__init__.py" "$D/utils" "$D/train_logmap" "$D/logmap_estimation" "$D/logmap_alignment" "$D/triangle_selection" "$C/" &&
      ln -s "$D/data/pretrained_models" "$C/data/pretrained_models" &&
      cut -d' ' -f1-3 "$DATA/${SHAPE}_pts.xyz" > "$C/data/test_data/$SHAPE.xyz" &&
      cd "$C" &&
      python logmap_estimation/eval_network.py &&
      python logmap_alignment/align_patches.py &&
      python logmap_alignment/eval_align_meshes.py &&
      python -c "import runpy; runpy.run_path('triangle_selection/select.py', run_name='__main__')" &&   # upstream script name shadows stdlib `select`; runpy avoids putting its dir first on sys.path
      cp "$C/data/test_data/select/final_mesh_$SHAPE.ply" "$OUT/$SHAPE.ply" ;;
    *) echo "not implemented: $METHOD"; return 3 ;;
  esac
}

GPULOG="$WORK/gpu.csv"
nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -lms 250 > "$GPULOG" 2>/dev/null &
GPUPID=$!
GPU0=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
# Anti-hang: hard wall-clock limit per run (SMOKE default 1 h; paper runs unlimited unless RUN_TIMEOUT is set,
# IGR at 100k epochs takes ~13-15 h). rc 124 = killed by timeout. Unbuffered python so the log shows live progress.
if [ "${SMOKE:-0}" = 1 ]; then TLIM="${RUN_TIMEOUT:-3600}"; else TLIM="${RUN_TIMEOUT:-0}"; fi
export PYTHONUNBUFFERED=1
rm -f "$OUT/$SHAPE".ply "$OUT/$SHAPE".obj   # never let a mesh from an earlier run count as this run's output
t0=$(date +%s.%N)
timeout -k 60 "$TLIM" /usr/bin/time -v -o "$WORK/time.txt" bash -c "$(declare -f make_p2s_dataset run_method); METHOD='$METHOD' SHAPE='$SHAPE' REPO='$REPO' OA='$OA' DATA='$DATA' OUT='$OUT' WORK='$WORK' run_method" > "$LOG" 2>&1
rc=$?
t1=$(date +%s.%N)
kill $GPUPID 2>/dev/null; wait $GPUPID 2>/dev/null
peak_gpu=$(sort -n "$GPULOG" | tail -1); peak_gpu=$(( ${peak_gpu:-0} - ${GPU0:-0} ))
peak_ram=$(( $(grep 'Maximum resident' "$WORK/time.txt" | awk '{print $NF}') / 1024 ))
secs=$(python3 -c "print(round($t1-$t0,1))")
# OK only if a mesh file exists AND has >0 faces (some repos swallow meshing errors and write an empty mesh)
MESHF=$(ls "$OUT/$SHAPE".ply "$OUT/$SHAPE".obj 2>/dev/null | head -1)
nf=$( [ -n "$MESHF" ] && python -c "import trimesh,sys; print(len(trimesh.load(sys.argv[1],process=False,force='mesh').faces))" "$MESHF" 2>/dev/null || echo 0)
if [ $rc -eq 0 ] && [ "${nf:-0}" -gt 0 ]; then st=OK; else st=FAIL; fi
[ "${SMOKE:-0}" = 1 ] && st="$st(smoke)"
[ $rc -eq 124 ] || [ $rc -eq 137 ] && st="$st(TIMEOUT ${TLIM}s)"
echo "$st $METHOD $SHAPE rc=$rc faces=${nf:-0} time=${secs}s peakRAM=${peak_ram}MB peakGPU=${peak_gpu}MB"
case $st in FAIL*) grep -v -E "it/s|^[[:space:]]*$" "$LOG" | tail -6;; esac
exit 0
