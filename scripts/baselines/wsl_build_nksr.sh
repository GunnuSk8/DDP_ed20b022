#!/usr/bin/env bash
# Build NKSR from source into nn_nksr (WSL). Needed because the official wheel index
# (nksr.huangjh.tech) no longer resolves; PyPI "nksr" is an empty 0.0.0 placeholder.
set -euo pipefail
source ~/miniforge3/etc/profile.d/conda.sh
conda activate nn_nksr
pip uninstall -y nksr || true

# CUDA 11.8 compiler + headers matching torch 2.0.0+cu118 (conda, no sudo)
conda install -y -c "nvidia/label/cuda-11.8.0" cuda-toolkit > /dev/null
pip install --no-cache-dir gitpython ninja open3d   # open3d needed by pycg (NKSR dependency) at import time

export CUDA_HOME="$CONDA_PREFIX"
export MAX_JOBS=2                    # limit parallel compiler processes (7.3 GB RAM machine)
export TORCH_CUDA_ARCH_LIST="7.5"    # GTX 1650 = Turing sm_75 only -> much faster build

SRC="/tmp/nksr_build"; rm -rf "$SRC"
cp -r "/mnt/c/Users/Guneet Khalsa/Desktop/DDP_ED20B022/final/DDP_ed20b022/other_approaches/reconstruction/neural_feedforward/NKSR/package" "$SRC"
cd "$SRC"
pip install --no-build-isolation -v . 2>&1 | tail -20
pip install --no-cache-dir "numpy<2"   # open3d pulls numpy 2, which breaks the compiled extension
conda clean -a -y > /dev/null
cd ~ && python -c "import nksr; print('nksr', nksr.__version__, hasattr(nksr, 'Reconstructor'))"
