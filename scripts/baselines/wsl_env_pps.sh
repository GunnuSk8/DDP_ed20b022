#!/usr/bin/env bash
# PPSurf in its own env "pps", with the package set and version constraints of the repo's pps.yml.
# Reason for a separate env: in the shared nn_torch2 env PPSurf outputs "No reconstruction" even on its own example.
# `mamba env create -f pps.yml` was OOM-killed while solving (6 channels incl. anaconda+defaults, WSL has 3.6 GB RAM),
# so the same packages are installed from pip wheels instead (tiny solve). Constraints mirror pps.yml:
#   python>=3.11, pytorch=2 (+CUDA), pytorch-lightning=2, pyg=2, pytorch-cluster=1, numpy=1, scikit-image=0, scipy=1,
#   pandas=1, overrides=7, pykdtree=1, laspy=2, pyglet=1, rtree=1, scikit-learn-intelex, openpyxl, pillow, tqdm,
#   tensorboard>=2.14, trimesh>=3.23, pysdf>=0.1, jsonargparse[signatures]>=4.7
# torch_geometric 2.5.3 = last version on the conda pyg channel (what pyg=2 in pps.yml resolves to); PyG 2.8 needs
# pyg-lib>=0.6 for voxel_grid, which has no torch-2.4 wheel.
# torch 2.4.1+cu121 is chosen because PyG publishes torch-cluster wheels for it (no compilation).
set -e
source ~/miniforge3/etc/profile.d/conda.sh
conda env list | grep -q "^pps " || conda create -y -n pps python=3.11
conda activate pps
pip install -q torch==2.4.1 --index-url https://download.pytorch.org/whl/cu121
pip install -q torch-cluster -f https://data.pyg.org/whl/torch-2.4.0+cu121.html
pip install -q "torch_geometric==2.5.3" "pytorch-lightning>=2,<3" "numpy>=1,<2" "scikit-image<1" "scipy>=1,<2" \
  "pandas>=1,<2" "overrides>=7,<8" "pykdtree>=1,<2" "laspy>=2,<3" "pyglet>=1,<2" "rtree>=1,<2" scikit-learn-intelex \
  openpyxl pillow tqdm intel-openmp "tensorboard>=2.14" "trimesh>=3.23,<4" "pysdf>=0.1" "jsonargparse[signatures]>=4.7"
# trimesh<4: PPSurf source/base/mesh.py calls remove_degenerate_faces/remove_duplicate_faces, removed in trimesh 4
python -c "import torch, torch_geometric, torch_cluster, pytorch_lightning as pl, numpy; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), 'pyg', torch_geometric.__version__, 'pl', pl.__version__, 'numpy', numpy.__version__)"
