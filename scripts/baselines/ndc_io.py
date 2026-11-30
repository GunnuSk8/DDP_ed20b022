"""NDC/UNDC input/output frame handling.

main.py (quick-test mode) loads a point cloud with normalize=False and maps it to the grid with
(x + 0.5) * grid_size, so it expects input already normalised the way the repo's own normaliser does it
(datasetpc.single_shape_pointcloud, normalize=True branch): bbox centre at the origin, bbox DIAGONAL = 1.
The authors' example inputs (examples/bunny.ply, tshirt.ply, mobius.ply) all have diagonal ~1.0.
The output .obj is in grid-index coordinates.

  prep <in_pts.ply> <out_pts.ply> <params.npy> : apply the repo's normalisation, save (centre, scale)
  post <in.obj> <out.obj> <params.npy> <grid>  : x = (v / grid - 0.5) * scale + centre  (back to our frame)
"""
import sys

import numpy as np
import trimesh

mode = sys.argv[1]
if mode == 'prep':
    v = trimesh.load(sys.argv[2], process=False).vertices.astype(np.float64)
    lo, hi = v.min(0), v.max(0)
    centre, scale = (lo + hi) / 2, float(np.sqrt(np.sum((hi - lo) ** 2)))
    trimesh.PointCloud((v - centre) / scale).export(sys.argv[3])
    np.save(sys.argv[4], np.concatenate([centre, [scale]]))
elif mode == 'post':
    m = trimesh.load(sys.argv[2], process=False, force='mesh')
    p = np.load(sys.argv[4])
    m.vertices = (m.vertices / float(sys.argv[5]) - 0.5) * p[3] + p[:3]
    m.export(sys.argv[3])
else:
    sys.exit(f'unknown mode {mode}')
