#!/usr/bin/env bash
# Neural Mesh Simplification (unofficial re-implementation of Potamias et al., CVPR 2022) env "nms".
# Exactly the README install: Python 3.12, torch 2.4.0 (+cu121 instead of cpu, as the README says to substitute),
# torch_cluster 1.6.3, torch_geometric 2.5.3, torch_scatter 2.1.2, torch_sparse 0.6.18, then requirements.txt and
# `pip install -e .`. No pretrained weights exist: examples/example.py runs an UNTRAINED model (smoke test only).
set -e
source ~/miniforge3/etc/profile.d/conda.sh
conda env list | grep -q "^nms " || conda create -y -n nms python=3.12
conda activate nms
REPO="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$REPO/other_approaches/simplification/NeuralMeshSimplification_unofficial"
pip install -q torch==2.4.0 torchvision==0.19.0 torchaudio==2.4.0 --index-url https://download.pytorch.org/whl/cu121
pip install -q torch_cluster==1.6.3 torch_geometric==2.5.3 torch_scatter==2.1.2 torch_sparse==0.6.18 \
  -f https://data.pyg.org/whl/torch-2.4.0+cu121.html
pip install -q -r requirements.txt
pip install -q -e .
python -c "import torch, torch_geometric, neural_mesh_simplification; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), 'pyg', torch_geometric.__version__)"
