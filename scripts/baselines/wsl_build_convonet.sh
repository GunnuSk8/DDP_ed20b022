#!/usr/bin/env bash
# ConvONet: build its CPU Cython/C++ extensions in place inside the shared nn_torch2 env.
# The repo's environment.yaml pins Python 3.6 / torch 1.4 (no CUDA 11 / sm_75-era wheels); the code itself only
# needs torch + torch_scatter, which nn_torch2 already has. Extensions are CPU-only (kd-tree, mcubes, mise, ...).
set -e
source ~/miniforge3/etc/profile.d/conda.sh
conda activate nn_torch2
REPO="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$REPO/other_approaches/reconstruction/neural_feedforward/ConvONet"
pip install -q "cython<3" plyfile h5py
# The repo ships a pre-generated kdtree.c from an old Cython that does not compile on Python 3.10;
# regenerate it from the repo's own kdtree.pyx (generated code only, no logic change).
cython -3 src/utils/libkdtree/pykdtree/kdtree.pyx -o src/utils/libkdtree/pykdtree/kdtree.c
MAX_JOBS=2 python setup.py build_ext --inplace
python -c "import src.utils.libmcubes, src.utils.libmise, src.utils.libkdtree; print('ConvONet extensions OK')"
