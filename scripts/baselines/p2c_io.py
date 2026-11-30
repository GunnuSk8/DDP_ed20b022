"""Point2CAD pipeline glue (run in env p2c with cwd = Point2CAD repo root, so `point2cad.utils` is importable).

  prep  <pts.npy> <sub.xyz> <sub.npy>             : 10k-point random subsample (seed 0) = ABC/ParseNet setting
  label <sub.npy> <parsenet _prediction.xyzc> <out.xyzc>
        : ParseNet's script writes its PCA-normalised points; rows keep the input order, so its labels are
          attached to the ORIGINAL subsample coordinates (Point2CAD main.py normalises again itself).
  post  <sub.npy> <clipped mesh.ply> <out.ply>
        : main.py runs utils.normalize_points (centre, PCA rotation, scale by max extent) and never undoes it.
          Recompute that transform with Point2CAD's own pca_numpy / rotation_matrix_a_to_b and invert it.
"""
import sys

import numpy as np
import trimesh

mode = sys.argv[1]
if mode == 'prep':
    pts = np.load(sys.argv[2])[:, :3].astype(np.float32)
    idx = np.random.default_rng(0).choice(len(pts), size=min(10000, len(pts)), replace=False)
    np.savetxt(sys.argv[3], pts[idx])
    np.save(sys.argv[4], pts[idx])
elif mode == 'label':
    sub = np.load(sys.argv[2])
    pred = np.loadtxt(sys.argv[3])
    assert len(pred) == len(sub), (len(pred), len(sub))
    np.savetxt(sys.argv[4], np.hstack([sub, pred[:, 3:4]]))
    print('segments:', len(np.unique(pred[:, 3])))
elif mode == 'post':
    import os
    sys.path.insert(0, os.getcwd())
    from point2cad.utils import EPS, pca_numpy, rotation_matrix_a_to_b  # Point2CAD's own functions
    p = np.load(sys.argv[2]).astype(np.float32)               # same float32 input main.py loads
    mean = np.mean(p, 0, keepdims=True)
    q = p - mean
    S, U = pca_numpy(q)
    R = rotation_matrix_a_to_b(U[:, np.argmin(S)], np.array([1, 0, 0]))
    q = (R @ q.T).T
    scale = np.max(np.max(q, 0) - np.min(q, 0)) + EPS
    m = trimesh.load(sys.argv[3], process=False, force='mesh')
    m.vertices = (np.linalg.inv(R) @ (m.vertices * scale).T).T + mean
    m.export(sys.argv[4])
else:
    sys.exit(f'unknown mode {mode}')
