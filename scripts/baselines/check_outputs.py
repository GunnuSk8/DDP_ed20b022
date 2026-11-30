"""Sanity check of every baseline output: face count and whether the mesh lies in the INPUT frame.
Usage (any env with numpy+trimesh, cwd = repo root): python scripts/baselines/check_outputs.py [method ...]
offset = max |mesh bbox - input point bbox| / input bbox diagonal. Small (< ~0.05) = same frame; large = the method
returned its own normalised frame (needs a back-transform) or the surface is badly wrong (inspect visually)."""
import glob
import os
import sys

import numpy as np
import trimesh

def load_off_polygons(path):
    """OFF with arbitrary polygons (Power Crust writes n-gons, which trimesh cannot load): fan-triangulate."""
    tok = open(path).read().split()
    assert tok[0] == 'OFF'
    nv, nf = int(tok[1]), int(tok[2])
    v = np.array(tok[4:4 + 3 * nv], dtype=float).reshape(nv, 3)
    i, tris = 4 + 3 * nv, []
    for _ in range(nf):
        k = int(tok[i]); idx = [int(t) for t in tok[i + 1:i + 1 + k]]; i += 1 + k
        tris += [[idx[0], idx[j], idx[j + 1]] for j in range(1, k - 1)]
    return trimesh.Trimesh(v, np.array(tris), process=False)


R = 'results'
methods = sys.argv[1:] or sorted(d for d in os.listdir(R) if os.path.isdir(os.path.join(R, d)))
print(f'{"method":24s} {"shape":8s} {"faces":>9s} {"offset":>7s}')
for m in methods:
    for f in sorted(glob.glob(f'{R}/{m}/*.ply') + glob.glob(f'{R}/{m}/*.obj') + glob.glob(f'{R}/{m}/*.off')):
        s = os.path.splitext(os.path.basename(f))[0]
        pf = f'test_data/normalized/{s}_pts.npy'
        if not os.path.exists(pf):
            continue
        p = np.load(pf)[:, :3]
        pb = np.array([p.min(0), p.max(0)])
        try:
            mesh = load_off_polygons(f) if f.endswith('.off') else trimesh.load(f, process=False, force='mesh')
            nf = len(mesh.faces)
            off = np.abs(mesh.bounds - pb).max() / np.linalg.norm(pb[1] - pb[0]) if nf else float('nan')
        except Exception as e:  # noqa: BLE001
            nf, off = 0, float('nan')
            print(f'{m:24s} {s:8s} load error: {e}')
            continue
        flag = '' if nf and off < 0.05 else '  <-- CHECK'
        print(f'{m:24s} {s:8s} {nf:9d} {off:7.3f}{flag}')
