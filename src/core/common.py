"""Functions shared by every stage: test meshes, mesh I/O, normals, bounding boxes, plotting."""
from pathlib import Path

import igl
import meshio
import numpy as np
import pyvista as pv
from scipy.spatial import cKDTree

REPO_DIR = Path(__file__).resolve().parents[2]
TEST_DATA_DIR = REPO_DIR / "test_data"
OUTPUTS_DIR = REPO_DIR / "src" / "outputs"

MESH_EXTENSIONS = {".ply", ".obj", ".off", ".stl"}

# Folders of test_data that hold meshes (point-cloud-only folders are left out).
# The heart is listed first so that it is always index 0.
TEST_MESH_FOLDERS = [
    ("heart", "heart"),
    ("berger", "berger/reconbench/mesh"),
    ("famous", "famous/famous_noisefree/03_meshes"),
    ("jacobson", "jacobson/data"),
    ("keenan", "keenan"),
    ("normalized", "normalized"),
]


# ---------------------------------------------------------------- test meshes

def list_test_meshes():
    """All test meshes as a fixed list of (name, path). Index 0 is the heart."""
    meshes = []
    for collection, folder in TEST_MESH_FOLDERS:
        files = sorted(
            f for f in (TEST_DATA_DIR / folder).rglob("*")
            if f.suffix.lower() in MESH_EXTENSIONS and "__MACOSX" not in f.parts
        )
        if collection == "normalized":            # only the ground-truth meshes, not the sampled points
            files = [f for f in files if f.stem.endswith("_gt")]
        for f in files:
            name = f.stem if collection == "heart" else f"{collection}_{f.stem}"
            meshes.append((name, f))
    return meshes


def show_test_meshes():
    """Print the index and name of every test mesh."""
    for index, (name, path) in enumerate(list_test_meshes()):
        print(f"{index:4d}  {name:45s} {path.relative_to(TEST_DATA_DIR)}")


def load_test_mesh(index=0):
    """Return (name, mesh) of test mesh number `index`."""
    name, path = list_test_meshes()[index]
    return name, load_mesh(path)


def output_dir(name):
    """Folder for the stage outputs of one test mesh: src/outputs/<name>/."""
    folder = OUTPUTS_DIR / name
    folder.mkdir(parents=True, exist_ok=True)
    return folder


# ---------------------------------------------------------------- mesh I/O

def load_mesh(path):
    """Read a mesh as a pyvista PolyData with float64 points.

    .vtk (our own stage outputs) is read with pyvista, .off (C++ tool outputs) with meshio.
    Every other format is read with igl, because pyvista's PLY/OBJ/STL readers convert points to float32.
    """
    path = Path(path)
    if path.suffix.lower() == ".vtk":
        return pv.read(path)
    if path.suffix.lower() == ".off":
        mesh = meshio.read(path)
        triangles = mesh.cells_dict.get("triangle", np.empty((0, 3)))
        return make_mesh(mesh.points, triangles)
    vertices, faces = igl.read_triangle_mesh(str(path))
    return make_mesh(vertices, faces)


def save_mesh(mesh, path):
    """Save a mesh in the .vtk format (keeps float64 points and all point/cell data arrays)."""
    mesh.save(str(path), binary=True)


def make_mesh(points, faces):
    """Triangle mesh from an (N, 3) point array and an (M, 3) face array (M may be 0)."""
    faces = np.asarray(faces, dtype=np.int64).reshape(-1, 3)
    return pv.PolyData.from_regular_faces(np.asarray(points, dtype=np.float64), faces)


def get_faces(mesh):
    """(M, 3) array of the triangle indices of a pyvista mesh."""
    if len(mesh.faces) == 0:
        return np.empty((0, 3), dtype=np.int64)
    return mesh.faces.reshape(-1, 4)[:, 1:]


# ---------------------------------------------------------------- geometry helpers

def compute_vertex_normals(mesh):
    """Per-vertex normals with igl: the plain average of the adjacent face normals.

    Uniform weighting is set explicitly: it was the default of the igl version the original code ran
    with (and reproduces its normals exactly), while newer igl versions default to area weighting.
    """
    return igl.per_vertex_normals(np.asarray(mesh.points, dtype=np.float64), get_faces(mesh),
                                  igl.PER_VERTEX_NORMALS_WEIGHTING_TYPE_UNIFORM)


def lookup_normals(query_points, points, normals, tolerance=1e-10):
    """Normals of `query_points`, taken from the identical point in `points` (match within `tolerance`)."""
    distances, indices = cKDTree(points).query(query_points)
    if np.any(distances > tolerance):
        raise ValueError("some query points are not in the point set")
    return normals[indices]


def find_point_index(points, target_point, tolerance=1e-10):
    """Index of the first point equal to `target_point` (within `tolerance`), or None."""
    distances = np.linalg.norm(points - np.asarray(target_point), axis=1)
    index = np.argmin(distances)
    return index if distances[index] < tolerance else None


def bounding_box(points, scale=1.0):
    """(min corner, max corner) of the axis-aligned box of `points`, scaled by `scale` about its centre."""
    min_point, max_point = points.min(axis=0), points.max(axis=0)
    centre = (min_point + max_point) / 2.0
    return centre + (min_point - centre) * scale, centre + (max_point - centre) * scale


def bbox_diagonal(points):
    """Length of the diagonal of the bounding box of `points`."""
    min_point, max_point = bounding_box(points)
    return np.linalg.norm(max_point - min_point)


def do_bboxes_intersect(box_a, box_b):
    """True if two (min, max) boxes overlap on all three axes (touching counts as overlapping)."""
    (min_a, max_a), (min_b, max_b) = box_a, box_b
    return bool(np.all(max_a >= min_b) and np.all(min_a <= max_b))


# ---------------------------------------------------------------- plotting

def label_colors(labels, seed=0):
    """One random but fixed RGB colour per label, returned per point."""
    unique_labels, point_label_index = np.unique(labels, return_inverse=True)
    palette = np.random.default_rng(seed).uniform(0.15, 0.95, size=(len(unique_labels), 3))
    return palette[point_label_index]


def plot_segments(points, labels, point_size=6):
    """Show points coloured by their label (one colour per segment)."""
    plotter = pv.Plotter()
    plotter.add_points(np.asarray(points), scalars=label_colors(labels), rgb=True,
                       point_size=point_size, render_points_as_spheres=True)
    plotter.show()


def plot_patches(patches):
    """Show the patch mesh of meshing.mesh_segments, one colour per patch."""
    plotter = pv.Plotter()
    plotter.add_mesh(patches, scalars=label_colors(patches.cell_data["segment_id"]), rgb=True, show_edges=True)
    plotter.show()


def plot_meshes(meshes, colors=None, wireframe=False):
    """Show several meshes together. `colors` is one colour per mesh (optional)."""
    plotter = pv.Plotter()
    for i, mesh in enumerate(meshes):
        color = colors[i] if colors else None
        plotter.add_mesh(mesh, color=color, style="wireframe" if wireframe else "surface", show_edges=not wireframe)
    plotter.show()


def plot_edges(points, edges, highlight=None, background=None):
    """Show line segments `edges` (index pairs into `points`).

    highlight:  optional indices of points to draw in red.
    background: optional mesh drawn semi-transparent behind the edges.
    """
    lines = np.hstack([np.full((len(edges), 1), 2), np.asarray(edges)]).ravel()
    plotter = pv.Plotter()
    if background is not None:
        plotter.add_mesh(background, color="lightblue", opacity=0.4)
    plotter.add_mesh(pv.PolyData(np.asarray(points), lines=lines), color="black", line_width=2)
    if highlight is not None and len(highlight) > 0:
        plotter.add_points(np.asarray(points)[highlight], color="red", point_size=10, render_points_as_spheres=True)
    plotter.show()
