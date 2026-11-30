#!/usr/bin/env bash
# Create the shared PyTorch-2 env for the neural baselines. Run inside WSL.
# PyTorch 2.1.2 + CUDA 11.8 is used because prebuilt PyG wheels (scatter/sparse/cluster)
# exist for exactly this combination, so nothing has to be compiled.
set -euo pipefail
source ~/miniforge3/etc/profile.d/conda.sh
ENV=nn_torch2

conda create -y -n $ENV python=3.10 > /dev/null
conda activate $ENV

pip install --no-cache-dir torch==2.1.2 torchvision==0.16.2 --index-url https://download.pytorch.org/whl/cu118
pip install --no-cache-dir torch_scatter torch_sparse torch_cluster -f https://data.pyg.org/whl/torch-2.1.0+cu118.html
pip install --no-cache-dir \
  "numpy<2" "setuptools<70" scipy scikit-image scikit-learn pandas openpyxl h5py cython tqdm pyyaml configargparse \
  "torch_geometric==2.5.3" "pytorch-lightning>=2,<2.3" "jsonargparse[signatures]>=4.7" overrides tensorboard \
  trimesh pykdtree rtree pysdf laspy plyfile open3d libigl matplotlib

conda clean -a -y > /dev/null
python - <<'EOF'
import torch, torch_scatter, torch_geometric, pytorch_lightning, trimesh, open3d, igl
print('torch', torch.__version__, 'cuda', torch.version.cuda, 'available', torch.cuda.is_available(),
      torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')
print('pyg', torch_geometric.__version__, 'lightning', pytorch_lightning.__version__)
EOF
