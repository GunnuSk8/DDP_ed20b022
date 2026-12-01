"""Stage 2: mesh every patch of the segmented point cloud separately with CGAL.

CGAL keeps the patch points exactly as given, so each patch mesh has the same vertices as its patch
(and the normals can be carried over by index). Patches CGAL cannot mesh stay as points without faces.
"""
import numpy as np

from . import common, cpp_tools


def split_by_segment(cloud):
    """{segment id: indices of its points in `cloud`}, in increasing segment id, points in cloud order."""
    labels = cloud["segment_id"]
    return {int(label): np.flatnonzero(labels == label) for label in np.unique(labels)}


def mesh_patch(points, method="scale_space"):
    """Faces of one patch, (M, 3) indices into `points` (M = 0 if CGAL produced none)."""
    patch_mesh = cpp_tools.reconstruct_open_surface(points, method)
    if patch_mesh is None:
        raise RuntimeError("open_surface_reconstruction produced no output")
    if not np.array_equal(patch_mesh.points, points):           # the faces index our points directly
        raise RuntimeError("open_surface_reconstruction changed the patch points")
    return common.get_faces(patch_mesh)


def mesh_segments(cloud, method="scale_space"):
    """Mesh every segment of `cloud`. Returns ONE mesh holding all patch meshes.

    Points are grouped by segment (increasing id). Point data: "Normals", "segment_id".
    Cell data: "segment_id" (the patch each triangle belongs to).
    """
    points, normals, point_ids, faces, face_ids = [], [], [], [], []
    offset = 0
    for segment_id, indices in split_by_segment(cloud).items():
        patch_points = cloud.points[indices]
        patch_faces = mesh_patch(patch_points, method)
        points.append(patch_points)
        normals.append(cloud["Normals"][indices])
        point_ids.append(np.full(len(indices), segment_id))
        faces.append(patch_faces + offset)
        face_ids.append(np.full(len(patch_faces), segment_id))
        offset += len(indices)

    patches = common.make_mesh(np.vstack(points), np.vstack(faces))
    patches["Normals"] = np.vstack(normals)
    patches.point_data["segment_id"] = np.concatenate(point_ids)
    patches.cell_data["segment_id"] = np.concatenate(face_ids)
    return patches


def get_patch(patches, segment_id):
    """One patch of the combined patch mesh, as its own mesh."""
    point_indices = np.flatnonzero(patches.point_data["segment_id"] == segment_id)
    faces = common.get_faces(patches)[patches.cell_data["segment_id"] == segment_id] - point_indices[0]
    return common.make_mesh(patches.points[point_indices], faces)
