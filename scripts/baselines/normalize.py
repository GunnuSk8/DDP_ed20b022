"""Normalise test meshes and export the oriented point clouds used as baseline input.

Each mesh is centred at the origin and scaled so its longest bounding-box side is 1
(it fits in [-0.5, 0.5]^3). The point cloud is the mesh vertices with libigl
per-vertex normals, the same input the thesis pipeline uses (clustering.ipynb).

Outputs per shape in test_data/normalized/:
  <name>_gt.ply   normalised ground-truth mesh
  <name>_pts.ply  vertices + normals (PLY)
  <name>_pts.xyz  "x y z nx ny nz" per line (ASCII)
  <name>_pts.npy  (N, 6) float32 array

Usage: python normalize.py
"""
from pathlib import Path

import igl
import numpy as np
import open3d as o3d
import trimesh

REPO = Path(__file__).resolve().parents[2]
TEST_DATA = REPO / 'test_data'
OUT = TEST_DATA / 'normalized'

SHAPES = {
    'bunny': TEST_DATA / 'jacobson/data/stanford-bunny.obj',
    'fandisk': TEST_DATA / 'jacobson/data/fandisk.obj',
    'cup34': TEST_DATA / 'famous/famous_noisefree/03_meshes/Cup34.ply',
}


def normalize(name, src):
    mesh = trimesh.load(src, process=False, force='mesh')
    mesh.remove_unreferenced_vertices()
    v = np.asarray(mesh.vertices, dtype=np.float64)
    f = np.asarray(mesh.faces, dtype=np.int64)

    lo, hi = v.min(axis=0), v.max(axis=0)
    v = (v - (lo + hi) / 2) / (hi - lo).max()

    n = igl.per_vertex_normals(v, f)
    n = np.nan_to_num(n)

    trimesh.Trimesh(v, f, process=False).export(OUT / f'{name}_gt.ply')

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(v)
    pcd.normals = o3d.utility.Vector3dVector(n)
    o3d.io.write_point_cloud(str(OUT / f'{name}_pts.ply'), pcd)

    pts = np.hstack([v, n]).astype(np.float32)
    np.savetxt(OUT / f'{name}_pts.xyz', pts, fmt='%.7f')
    np.save(OUT / f'{name}_pts.npy', pts)

    zero_normals = int((np.linalg.norm(n, axis=1) < 1e-8).sum())
    print(f'{name:8} verts={len(v):7} faces={len(f):7} '
          f'bbox={np.round(v.max(0) - v.min(0), 4)} zero_normals={zero_normals}')


if __name__ == '__main__':
    OUT.mkdir(parents=True, exist_ok=True)
    for name, src in SHAPES.items():
        normalize(name, src)
