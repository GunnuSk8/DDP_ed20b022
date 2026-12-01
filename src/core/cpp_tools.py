"""Python wrappers around the C++ tools in Cpp_Executables/.

Every call works the same way: make a fresh temporary folder, write the input mesh files there,
run the executable inside that folder, read its output files back, delete the folder.
C++ tools exchange .off files, except open_surface_reconstruction, which reads/writes .ply (happly).
"""
import os
import shutil
import subprocess
import tempfile

import numpy as np
import pyvista as pv

from . import common

EXECUTABLES_DIR = os.path.join(os.path.dirname(__file__), "Cpp_Executables")


def write_point_cloud_ply(path, points):
    """Binary PLY with float64 x, y, z only (happly reads these exactly; no precision is lost)."""
    points = np.ascontiguousarray(points, dtype="<f8")
    header = ("ply\nformat binary_little_endian 1.0\n"
              f"element vertex {len(points)}\n"
              "property double x\nproperty double y\nproperty double z\nend_header\n")
    with open(path, "wb") as f:
        f.write(header.encode("ascii"))
        f.write(points.tobytes())


def run_executable(exe_name, input_files, output_files=(), directory=None):
    """Run one C++ tool inside a temporary folder.

    input_files:  {file name: pyvista mesh}. Each is written to the temporary folder and passed as a
                  command-line argument (in this order). .ply inputs are written as point clouds.
    output_files: file names the tool writes into its working folder; each is read back.
    Returns (exit code, list of output meshes). A missing output is None; exit code is None if the
    tool could not be started.
    """
    executable_dir = directory or EXECUTABLES_DIR
    work_dir = tempfile.mkdtemp(prefix="tmp_" + exe_name + "_", dir=executable_dir)
    try:
        for file_name, mesh in input_files.items():
            path = os.path.join(work_dir, file_name)
            if file_name.endswith(".ply"):
                write_point_cloud_ply(path, mesh.points)
            else:
                pv.save_meshio(path, mesh)
        for file_name in output_files:                       # tools expect their output folders to exist
            os.makedirs(os.path.dirname(os.path.join(work_dir, file_name)), exist_ok=True)

        command = [os.path.join(executable_dir, exe_name)] + list(input_files)
        try:
            result = subprocess.run(command, capture_output=True, text=True, cwd=work_dir)
        except OSError as error:
            print(f"[{exe_name}] could not run: {error}")
            return None, [None] * len(output_files)

        outputs = []
        for file_name in output_files:
            path = os.path.join(work_dir, file_name)
            outputs.append(common.load_mesh(path) if os.path.exists(path) else None)
        if any(output is None for output in outputs):
            print(f"[{exe_name}] exit code {result.returncode}, missing output. stderr:\n{result.stderr[-2000:]}")
        return result.returncode, outputs
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)


def reconstruct_open_surface(points, method="scale_space", directory=None):
    """Mesh one patch of points with CGAL (open_surface_reconstruction.exe).

    method: "scale_space" (Scale-Space reconstruction) or "advancing_front".
    The returned mesh has exactly the input points, in the same order; it has no faces if CGAL made none.
    """
    suffix = {"scale_space": "ScaleFaceOutput.ply", "advancing_front": "AdvancingFrontOutput.ply"}[method]
    # the executable writes clusterMesh/<input file name><suffix> for both methods
    output_name = os.path.join("clusterMesh", "patch.ply" + suffix)
    _, (patch_mesh,) = run_executable("open_surface_reconstruction", {"patch.ply": pv.PolyData(points)},
                                      [output_name], directory)
    return patch_mesh


def fill_holes(mesh_with_holes, directory=None):
    """Fill every hole with CGAL triangulate_refine_and_fair_hole (hole_filling_example_LCC.exe)."""
    if mesh_with_holes.n_points == 0 or mesh_with_holes.n_cells == 0:
        return mesh_with_holes.copy()
    _, (filled,) = run_executable("hole_filling_example_LCC", {"mesh_with_holes.off": mesh_with_holes},
                                  ["holes-filled.off"], directory)
    return filled.extract_surface(algorithm="dataset_surface") if filled is not None else None


def mesh_union(mesh1, mesh2, directory=None):
    """Boolean union of two closed meshes with libigl + CGAL (611_Union.exe)."""
    if mesh1.n_points == 0 or mesh1.n_cells == 0:
        return mesh2.copy() if mesh2.n_points > 0 else mesh1.copy()
    if mesh2.n_points == 0 or mesh2.n_cells == 0:
        return mesh1.copy()
    _, (union,) = run_executable("611_Union", {"mesh1.off": mesh1, "mesh2.off": mesh2},
                                 ["union_output.off"], directory)
    return union.extract_surface(algorithm="dataset_surface") if union is not None else None


def is_self_intersecting(mesh, directory=None):
    """True if the mesh has self-intersecting triangles (self_intersections_example.exe exits with 0 if not)."""
    if mesh.n_points == 0 or mesh.n_cells == 0:
        return False
    exit_code, _ = run_executable("self_intersections_example", {"test_self_intersect.off": mesh}, [], directory)
    return exit_code != 0        # a tool that could not run (None) also counts as "self-intersecting"
