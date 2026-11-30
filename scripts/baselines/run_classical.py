"""Run the library-based classical baselines (Open3D, pymeshlab, PolyFit) on one shape.

Reconstruction methods read  test_data/normalized/<shape>_pts.ply  (vertices + normals).
Simplification/remeshing methods read  test_data/normalized/<shape>_gt.ply.
Output: results/<method>/<shape>.ply

Usage:
  python run_classical.py <method> <shape> [--ratio 0.25]
  python run_classical.py all <shape>
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import open3d as o3d
import pymeshlab as ml

REPO = Path(__file__).resolve().parents[2]
DATA = REPO / 'test_data' / 'normalized'
RESULTS = REPO / 'results'


def load_points(shape):
    pcd = o3d.io.read_point_cloud(str(DATA / f'{shape}_pts.ply'))
    assert pcd.has_normals(), 'input point cloud has no normals'
    return pcd


def mean_spacing(pcd):
    return float(np.mean(pcd.compute_nearest_neighbor_distance()))


def save_o3d(mesh, out):
    o3d.io.write_triangle_mesh(str(out), mesh)


def save_ml(ms, out):
    ms.save_current_mesh(str(out))


# ---------------- reconstruction ----------------

def bpa_o3d(shape, out, args):
    pcd = load_points(shape)
    d = mean_spacing(pcd)
    radii = o3d.utility.DoubleVector([d, 2 * d, 4 * d])
    save_o3d(o3d.geometry.TriangleMesh.create_from_point_cloud_ball_pivoting(pcd, radii), out)


def poisson_o3d(shape, out, args):
    pcd = load_points(shape)
    mesh, _ = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(pcd, depth=9)
    save_o3d(mesh, out)


def alpha_o3d(shape, out, args):
    pcd = load_points(shape)
    alpha = 4 * mean_spacing(pcd)
    save_o3d(o3d.geometry.TriangleMesh.create_from_point_cloud_alpha_shape(pcd, alpha), out)


def _ml_points(shape):
    ms = ml.MeshSet()
    ms.load_new_mesh(str(DATA / f'{shape}_pts.ply'))
    return ms


def spsr_pml(shape, out, args):
    ms = _ml_points(shape)
    ms.generate_surface_reconstruction_screened_poisson(depth=9)
    save_ml(ms, out)


def bpa_pml(shape, out, args):
    ms = _ml_points(shape)
    ms.generate_surface_reconstruction_ball_pivoting()
    save_ml(ms, out)


def rimls_pml(shape, out, args):
    ms = _ml_points(shape)
    ms.generate_marching_cubes_rimls(resolution=200)
    save_ml(ms, out)


def apss_pml(shape, out, args):
    ms = _ml_points(shape)
    ms.generate_marching_cubes_apss(resolution=200)
    save_ml(ms, out)


def polyfit_ransac(shape, out, args):
    """Iterative RANSAC planes (Open3D) -> vg file -> PolyFit (SCIP solver)."""
    import polyfit

    pcd = load_points(shape)
    pts, nrm = np.asarray(pcd.points), np.asarray(pcd.normals)
    remaining = np.arange(len(pts))
    min_pts = max(50, len(pts) // 200)
    groups = []
    while len(remaining) >= min_pts and len(groups) < 100:
        sub = pcd.select_by_index(remaining.tolist())
        plane, inl = sub.segment_plane(distance_threshold=0.005, ransac_n=3, num_iterations=2000)
        if len(inl) < min_pts:
            break
        groups.append((plane, remaining[inl]))
        remaining = np.delete(remaining, inl)

    vg = out.with_suffix('.vg')
    rng = np.random.default_rng(0)
    with open(vg, 'w') as f:
        f.write(f'num_points: {len(pts)}\n')
        np.savetxt(f, pts, fmt='%.7f')
        f.write(f'num_colors: {len(pts)}\n')
        np.savetxt(f, np.full((len(pts), 3), 0.5), fmt='%.2f')
        f.write(f'num_normals: {len(pts)}\n')
        np.savetxt(f, nrm, fmt='%.7f')
        f.write(f'num_groups: {len(groups)}\n')
        for i, (plane, idx) in enumerate(groups):
            c = rng.random(3)
            f.write('group_type: 0\nnum_group_parameters: 4\n')
            f.write('group_parameters: ' + ' '.join(f'{x:.7f}' for x in plane) + '\n')
            f.write(f'group_label: plane_{i}\n')
            f.write('group_color: ' + ' '.join(f'{x:.3f}' for x in c) + '\n')
            f.write(f'group_num_point: {len(idx)}\n')
            f.write(' '.join(map(str, idx)) + '\n')
            f.write('num_children: 0\n')
    print(f'  {len(groups)} planes, {len(remaining)} unassigned points')

    polyfit.initialize()
    pc = polyfit.read_point_set(str(vg))
    mesh = polyfit.reconstruct(pc, polyfit.SCIP, 0.43, 0.27, 0.3)
    if not mesh:
        raise RuntimeError('PolyFit reconstruction failed')
    obj = out.with_suffix('.obj')
    polyfit.save_mesh(str(obj), mesh)
    ms = ml.MeshSet()
    ms.load_new_mesh(str(obj))
    ms.meshing_poly_to_tri() if hasattr(ms, 'meshing_poly_to_tri') else None
    save_ml(ms, out)


# ---------------- simplification / remeshing ----------------

def _ml_mesh(shape):
    ms = ml.MeshSet()
    ms.load_new_mesh(str(DATA / f'{shape}_gt.ply'))
    return ms


def qem_pml(shape, out, args):
    ms = _ml_mesh(shape)
    ms.meshing_decimation_quadric_edge_collapse(
        targetperc=args.ratio, preserveboundary=True, preservenormal=True,
        preservetopology=True, planarquadric=True)
    save_ml(ms, out)


def vertex_clustering_o3d(shape, out, args):
    mesh = o3d.io.read_triangle_mesh(str(DATA / f'{shape}_gt.ply'))
    n_target = int(len(mesh.vertices) * args.ratio)
    # bisection on voxel size to hit roughly the target vertex count
    lo, hi = 1e-4, 0.2
    best = None
    for _ in range(25):
        vs = (lo + hi) / 2
        m = mesh.simplify_vertex_clustering(voxel_size=vs)
        best = m
        if len(m.vertices) > n_target:
            lo = vs
        else:
            hi = vs
    save_o3d(best, out)


def isotropic_remesh_pml(shape, out, args):
    ms = _ml_mesh(shape)
    ms.meshing_isotropic_explicit_remeshing(targetlen=ml.PercentageValue(1.0))
    save_ml(ms, out)


METHODS = {
    'bpa_o3d': bpa_o3d,
    'poisson_o3d': poisson_o3d,
    'alpha_o3d': alpha_o3d,
    'spsr_pml': spsr_pml,
    'bpa_pml': bpa_pml,
    'rimls_pml': rimls_pml,
    'apss_pml': apss_pml,
    'polyfit_ransac': polyfit_ransac,
    'qem_pml': qem_pml,
    'vertex_clustering_o3d': vertex_clustering_o3d,
    'isotropic_remesh_pml': isotropic_remesh_pml,
}


def run(method, shape, args):
    out_dir = RESULTS / method
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f'{shape}.ply'
    t0 = time.perf_counter()
    try:
        METHODS[method](shape, out, args)
        m = o3d.io.read_triangle_mesh(str(out))
        print(f'OK    {method:22} {shape:8} {time.perf_counter() - t0:7.2f}s  '
              f'V={len(m.vertices):7} F={len(m.triangles):7}')
        return True
    except Exception as e:
        print(f'FAIL  {method:22} {shape:8} {time.perf_counter() - t0:7.2f}s  {type(e).__name__}: {e}')
        return False


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('method', choices=[*METHODS, 'all'])
    p.add_argument('shape')
    p.add_argument('--ratio', type=float, default=0.25, help='target vertex/face fraction for simplification')
    a = p.parse_args()
    methods = METHODS if a.method == 'all' else [a.method]
    ok = all([run(m, a.shape, a) for m in methods])
    sys.exit(0 if ok else 1)
