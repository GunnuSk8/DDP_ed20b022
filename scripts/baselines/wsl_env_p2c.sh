#!/usr/bin/env bash
# Point2CAD (+ ParseNet segmentation) env "p2c".
# Authors' route = Docker (nvcr pytorch 21.05, Python 3.7) or building PyMesh from source with apt packages.
# Here: no Docker, no sudo. So: Python 3.7 (same as their Dockerfile) + PyMesh's OFFICIAL prebuilt wheel
# pymesh2-0.3-cp37 (github.com/PyMesh/PyMesh/releases/tag/v0.3) instead of building commit 384ba882.
# Runtime libs PyMesh links against (gmp, mpfr) come from conda-forge instead of apt.
# Python deps = Point2CAD build/requirements.txt (geomdl numpy open3d pyvista rtree scipy torch tqdm trimesh),
# numpy pinned to the last py3.7 release line; torch 1.13.1+cu117 is the newest torch for Python 3.7.
set -e
source ~/miniforge3/etc/profile.d/conda.sh
conda env list | grep -q "^p2c " || conda create -y -n p2c -c conda-forge python=3.7 gmp mpfr
conda activate p2c
pip install -q torch==1.13.1 --index-url https://download.pytorch.org/whl/cu117
pip install -q "numpy<1.22" geomdl open3d pyvista rtree scipy tqdm trimesh
# ParseNet src/ (segmentation network code) additionally imports these (found with check_imports.py)
pip install -q lapsolver lap h5py ipdb transforms3d
WHL=/tmp/pymesh2-0.3-cp37-cp37m-linux_x86_64.whl
[ -f "$WHL" ] || wget -q -O "$WHL" https://github.com/PyMesh/PyMesh/releases/download/v0.3/pymesh2-0.3-cp37-cp37m-linux_x86_64.whl
pip install -q "$WHL"
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"
python -c "import pymesh, torch, open3d; print('pymesh', pymesh.__version__, 'torch', torch.__version__, 'cuda', torch.cuda.is_available())"
