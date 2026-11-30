#!/usr/bin/env bash
# PPSurf in its own env, created from the repo's pps.yml UNCHANGED (env name "pps").
# Reason: in the shared nn_torch2 env PPSurf outputs "No reconstruction" even on its own bundled example,
# so we use exactly the dependency set the authors specify.
set -e
source ~/miniforge3/etc/profile.d/conda.sh
REPO="$(cd "$(dirname "$0")/../.." && pwd)"
PPS="$REPO/other_approaches/reconstruction/neural_feedforward/PPSurf"
conda env list | grep -q "^pps " || mamba env create -f "$PPS/pps.yml" -y
conda activate pps
python -c "import torch, torch_geometric, pytorch_lightning as pl, numpy; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), 'pyg', torch_geometric.__version__, 'pl', pl.__version__, 'numpy', numpy.__version__)"
