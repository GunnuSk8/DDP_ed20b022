#!/usr/bin/env bash
# NKSR env (WSL). The nksr package ships prebuilt wheels only for specific torch versions;
# torch 2.0.0 + cu118 is the combination listed in the NKSR README.
set -euo pipefail
source ~/miniforge3/etc/profile.d/conda.sh
conda create -y -n nn_nksr python=3.10 > /dev/null
conda activate nn_nksr
pip install --no-cache-dir torch==2.0.0 --index-url https://download.pytorch.org/whl/cu118
pip install --no-cache-dir "numpy<2" "setuptools<70" trimesh
pip install --no-cache-dir torch-scatter -f https://data.pyg.org/whl/torch-2.0.0+cu118.html
pip install --no-cache-dir nksr -f https://nksr.huangjh.tech/whl/torch-2.0.0+cu118.html
conda clean -a -y > /dev/null
python -c "import torch, nksr; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), '| nksr ok')"
