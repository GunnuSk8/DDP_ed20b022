#!/usr/bin/env bash
# Extra packages for nn_torch2 needed by individual repos (found by scanning their imports):
#   pytorch3d        -> Shape As Points, VoroMesh
#   pyhocon, GPUtil  -> IGR
#   PyMCubes         -> NMC, NeurCADRecon
#   point_cloud_utils-> NKSR examples, DGNN
#   polyscope        -> PointTriNet (imported at top level)
set -euo pipefail
source ~/miniforge3/etc/profile.d/conda.sh
conda activate nn_torch2

pip install --no-cache-dir "setuptools<70"
pip install --no-cache-dir pyhocon GPUtil PyMCubes point_cloud_utils polyscope meshio ipdb imageio mkl "opencv-python-headless<4.11" scikit-video cmapy numba tensorboardX torchinfo huggingface_hub   # skvideo,cmapy -> SIREN; numba,tensorboardX,torchinfo -> NeurCADRecon; huggingface_hub -> NMS; meshio -> PointTriNet; ipdb, imageio, mkl, cv2 -> Shape As Points
# Official prebuilt pytorch3d wheel for py3.10 / CUDA 11.8 / torch 2.1.x
pip install --no-cache-dir pytorch3d -f https://dl.fbaipublicfiles.com/pytorch3d/packaging/wheels/py310_cu118_pyt210/download.html \
  || echo "PYTORCH3D_WHEEL_FAILED"

python -c "import pytorch3d; from pytorch3d.ops import knn_points; print('pytorch3d', pytorch3d.__version__)" || echo "PYTORCH3D_IMPORT_FAILED"

python - <<'PY'
import numpy, torch, torch_scatter, torch_geometric, pytorch_lightning, trimesh, open3d, igl, mcubes, pyhocon
print('numpy', numpy.__version__, '| torch', torch.__version__, 'cuda', torch.version.cuda,
      'available', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')
print('pyg', torch_geometric.__version__, '| lightning', pytorch_lightning.__version__)
PY
