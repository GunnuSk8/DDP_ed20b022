#!/usr/bin/env bash
# DSE Meshing env "dse". README prerequisites: CUDA + cuDNN, Python 3.6, TensorFlow 1.15; pip numpy scipy trimesh;
# C++ post-process (triangle_selection/postprocess, cmake + annoy submodule).
# Here: Python 3.7 (TF 1.15's newest supported Python; 3.6 also works but 3.7 has more wheels),
# tensorflow-gpu 1.15.5 from PyPI, CUDA 10.0 runtime + cuDNN 7.6 from conda-forge (no sudo; the GTX 1650 driver
# runs the CUDA 10.0 runtime). numpy<1.19 as required by TF 1.15.
set -e
source ~/miniforge3/etc/profile.d/conda.sh
# create, then always (re)install the same specs: completes a half-built env (no-op when already complete)
conda env list | grep -q "^dse " || mamba create -y -n dse --override-channels -c conda-forge python=3.7
mamba install -y -n dse --override-channels -c conda-forge python=3.7 cudatoolkit=10.0 "cudnn=7.6" cmake
conda activate dse
# scikit-learn: imported by logmap_estimation/ and logmap_alignment/ (KDTree) but not listed in the README
pip install -q tensorflow-gpu==1.15.5 "numpy<1.19" scipy trimesh "protobuf<3.21" "scikit-learn<1.1"
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"
python -c "import tensorflow as tf; print('tf', tf.__version__, 'gpu', tf.test.is_gpu_available())" 2>&1 | grep -E "^tf |Error" | tail -3
REPO="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$REPO/other_approaches/reconstruction/neural_triangulation/DSE_Meshing/triangle_selection/postprocess"
ls annoy/src >/dev/null 2>&1 || git -C "$REPO/other_approaches/reconstruction/neural_triangulation/DSE_Meshing" submodule update --init --recursive
mkdir -p build && cd build && cmake .. -DCMAKE_BUILD_TYPE=Release > /dev/null && make -j2 2>&1 | tail -3
ls -la
