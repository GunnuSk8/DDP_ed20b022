"""NKSR reconstruction of one oriented point cloud.
Usage: python nksr_run.py <pts.npy (N,6)> <out.ply> <checkpoint.pth>
"""
import sys

import numpy as np
import torch
import trimesh

import nksr

pts_file, out_file, ckpt = sys.argv[1:4]
pts = np.load(pts_file)
device = torch.device('cuda:0')
xyz = torch.from_numpy(pts[:, :3]).float().to(device)
nrm = torch.from_numpy(pts[:, 3:6]).float().to(device)

reconstructor = nksr.Reconstructor(device)  # default "ks" kitchen-sink model
field = reconstructor.reconstruct(xyz, nrm, detail_level=1.0)
mesh = field.extract_dual_mesh(mise_iter=1)
trimesh.Trimesh(mesh.v.cpu().numpy(), mesh.f.cpu().numpy(), process=False).export(out_file)
print('V', len(mesh.v), 'F', len(mesh.f))
