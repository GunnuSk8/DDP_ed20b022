"""ConvONet inference on one point cloud with a pretrained object-level model (run from the ConvONet repo dir).

Usage: python convonet_run.py <pts.npy (N x >=3)> <out.ply> [config]   (default config: shapenet_3plane pretrained)

Mirrors the repo's generate.py (same config loading, model, checkpoint and Generator3D.generate_mesh), but feeds
our point cloud directly instead of a ShapeNet-format dataset folder.
Decisions (see SETUP_LOG.md):
- 3000 input points, randomly subsampled with a fixed seed: the pointcloud_n the model was trained and evaluated with.
- No added noise (the config's pointcloud_noise=0.005 is the paper's noisy-input benchmark; our inputs are exact).
- Our shapes are already centred with longest side 1, which is ShapeNet's normalisation for this model.
- Mesh extraction exactly as in the config: MISE resolution_0=32, upsampling_steps=2 (128^3), threshold 0.2.
"""
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.getcwd())
from src import config  # noqa: E402
from src.checkpoints import CheckpointIO  # noqa: E402

pts_path, out_path = sys.argv[1], sys.argv[2]
cfg_path = sys.argv[3] if len(sys.argv) > 3 else 'configs/pointcloud/pretrained/shapenet_3plane.yaml'
cfg = config.load_config(cfg_path, 'configs/default.yaml')
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

name = os.path.splitext(os.path.basename(cfg_path))[0]
ckpt = os.path.abspath(os.path.join('pretrained', 'pointcloud', name + '.pt'))
model = config.get_model(cfg, device=device, dataset=None)
CheckpointIO('.', model=model).load(ckpt)
model.eval()
generator = config.get_generator(model, cfg, device=device)

pts = np.load(pts_path)[:, :3].astype(np.float32)
n = cfg['data']['pointcloud_n']
idx = np.random.default_rng(0).choice(len(pts), size=min(n, len(pts)), replace=False)
inputs = torch.from_numpy(pts[idx]).unsqueeze(0)

with torch.no_grad():
    mesh, stats = generator.generate_mesh({'inputs': inputs})
mesh.export(out_path)
print(f'ConvONet {name}: {len(pts)} pts -> {len(idx)} inputs -> V={len(mesh.vertices)} F={len(mesh.faces)}', stats)
