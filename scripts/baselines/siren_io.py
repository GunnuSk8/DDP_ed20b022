"""Map a SIREN SDF mesh back to the input frame.

SIREN's dataio.PointCloud (keep_aspect_ratio=True, the default used by train_sdf.py) does:
  c = xyz - mean(xyz);  y = ((c - min(c)) / (max(c) - min(c)) - 0.5) * 2      (min/max scalars over all coords)
and test_sdf.py extracts the mesh in that [-1, 1] frame. Inverse:
  xyz = (y / 2 + 0.5) * (max(c) - min(c)) + min(c) + mean(xyz)

Usage: python siren_io.py <input .xyz used for training> <siren mesh.ply> <out.ply>
"""
import sys

import numpy as np
import trimesh

xyz = np.genfromtxt(sys.argv[1])[:, :3]
mean = xyz.mean(0)
c = xyz - mean
cmin, cmax = c.min(), c.max()
m = trimesh.load(sys.argv[2], process=False, force='mesh')
m.vertices = (m.vertices / 2 + 0.5) * (cmax - cmin) + cmin + mean
m.export(sys.argv[3])
