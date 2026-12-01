"""Stage 3: close the cracks (gaps) between neighbouring patch meshes.

Steps (one function each):
  1. boundary points + edges of all patches, plus points that belong to no face   find_boundary_points
  2. boundary loops (ordered point indices)                                      find_boundary_loops
  3. candidate loop pairs: enlarged bounding boxes overlap                       find_neighbouring_loops
  4. for each pair:                                                              stitch_crack
       crack points (k-nearest-neighbour matches between the two loops)          find_crack_points
       shortest arc of each loop through its crack points                        find_path_through_target
       polygon = arc A + reversed arc B                                          build_crack_polygon
       project it to a plane, remove one self-intersection if there is exactly one
       triangulate it (constrained Delaunay)                                     triangulate_polygon
  5. merge patches + crack meshes into one mesh                                  merge_meshes
"""
from itertools import combinations

import numpy as np
import networkx as nx
import triangle as tr
import trimesh
from shapely.geometry import LinearRing, LineString
from sklearn.neighbors import NearestNeighbors

from . import common


# ---------------------------------------------------------------- 1. boundary

def find_isolated_points(points, faces):
    """Indices of points used by no face, in increasing order."""
    return np.setdiff1d(np.arange(len(points)), faces.ravel())


def find_boundary_points(mesh):
    """Boundary points and boundary edges of `mesh`; points in no face are appended as extra boundary points.

    Returns (boundary_points (N, 3), edges (E, 2) indices into boundary_points).
    """
    boundary = mesh.extract_feature_edges(boundary_edges=True, feature_edges=False,
                                          manifold_edges=False, non_manifold_edges=False)
    boundary_points = np.array(boundary.points, dtype=np.float64)
    edges = boundary.lines.reshape(-1, 3)[:, 1:3]          # each line is stored as [2, i, j]

    for point in mesh.points[find_isolated_points(mesh.points, common.get_faces(mesh))]:
        # Kept from the original code: `point not in boundary_points` on numpy arrays is True only if no
        # coordinate of `point` equals the same coordinate of any boundary point (not a whole-point test).
        if not (boundary_points == point).any():
            boundary_points = np.vstack((boundary_points, point))
    return boundary_points, edges


# ---------------------------------------------------------------- 2. loops

def find_boundary_loops(boundary_points, edges):
    """Connected boundary components, each as a list of point indices ordered along the loop (DFS order)."""
    graph = nx.Graph()
    graph.add_edges_from(edges)
    graph.add_nodes_from(range(len(boundary_points)))      # also the isolated points (single-point "loops")
    loops = []
    for component in nx.connected_components(graph):
        start = next(iter(component))
        loops.append([int(i) for i in nx.dfs_tree(graph.subgraph(component), start)])
    return loops


# ---------------------------------------------------------------- 3. neighbouring loops

def find_neighbouring_loops(loops, boundary_points, bbox_scale=1.4):
    """Pairs (i, j), i < j, of loops whose bounding boxes, enlarged `bbox_scale` times, overlap."""
    boxes = [common.bounding_box(boundary_points[loop], bbox_scale) for loop in loops]
    return [(i, j) for i, j in combinations(range(len(loops)), 2) if common.do_bboxes_intersect(boxes[i], boxes[j])]


def find_nearest_neighbours(boundary_points, k=5):
    """For every boundary point: indices of its k-1 nearest other boundary points (k includes the point itself)."""
    _, indices = NearestNeighbors(n_neighbors=k).fit(boundary_points).kneighbors(boundary_points)
    return indices[:, 1:]


# ---------------------------------------------------------------- 4. one crack

def find_crack_points(loop_a, loop_b, boundary_points, neighbours):
    """Points of A that have a point of B among their nearest neighbours, together with that closest B point.

    Returns (crack, crack_a, crack_b): all crack point indices, and the ones on loop A and on loop B.
    """
    in_b = set(loop_b)
    crack = []
    for index_a in loop_a:
        matches = [(np.linalg.norm(boundary_points[index_a] - boundary_points[n]), n)
                   for n in neighbours[index_a] if n in in_b]
        if matches:
            matches.sort(key=lambda match: match[0])
            crack += [index_a, int(matches[0][1])]
    crack = list(set(crack))
    in_a = set(loop_a)
    return crack, [i for i in crack if i in in_a], [i for i in crack if i in in_b]


def find_path_through_target(ordered_indices, target_indices):
    """Shortest arc of the closed loop `ordered_indices` that contains all `target_indices` ([] if none)."""
    if target_indices is None or len(target_indices) < 2:
        return []
    # positions of the targets along the loop; the loop is cut open at the largest gap between them
    positions = sorted(ordered_indices.index(t) for t in target_indices if t in ordered_indices)
    n, loop_length = len(positions), len(ordered_indices)
    largest_gap = (0, 0, 0)
    for i in range(n):
        gap = (positions[(i + 1) % n] - positions[i]) % loop_length
        if gap > largest_gap[0]:
            largest_gap = (gap, positions[i], positions[(i + 1) % n])
    lower, higher = min(largest_gap[1:]), max(largest_gap[1:])

    # the two arcs between the cut points; keep one that contains every target (the shorter if both do)
    path_in = ordered_indices[lower:higher + 1]
    path_out = ordered_indices[higher:] + ordered_indices[:lower + 1]
    in_valid = all(t in path_in for t in target_indices)
    out_valid = all(t in path_out for t in target_indices)
    if in_valid and out_valid:
        return path_in if len(path_in) < len(path_out) else path_out
    if in_valid:
        return path_in
    if out_valid:
        return path_out
    return []


def build_crack_polygon(path_a, path_b, boundary_points):
    """Closed polygon (ordered 3-D points): arc A followed by arc B walked back.

    Arc B is first flipped if its end is closer to the start of A than its start is (as in the original).
    Returns (polygon points, number of points that come from arc A).
    """
    start_a = boundary_points[path_a[0]]
    if np.linalg.norm(start_a - boundary_points[path_b[-1]]) < np.linalg.norm(start_a - boundary_points[path_b[0]]):
        path_b = path_b[::-1]
    polygon = np.vstack([boundary_points[path_a], boundary_points[path_b][::-1]])
    return polygon, len(path_a)


def get_plane_basis(normal):
    """Two orthonormal vectors spanning the plane perpendicular to `normal`."""
    normal = normal / np.linalg.norm(normal)
    helper = np.array([1, 0, 0]) if abs(normal[0]) < abs(normal[1]) else np.array([0, 1, 0])
    e1 = np.cross(normal, helper)
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(normal, e1)
    e2 /= np.linalg.norm(e2)
    return e1, e2


def project_points_to_plane(points3d, origin, normal):
    """2-D coordinates of `points3d` projected onto the plane through `origin` perpendicular to `normal`."""
    normal = normal / np.linalg.norm(normal)
    e1, e2 = get_plane_basis(normal)
    projected = points3d - np.outer(np.dot(points3d - origin, normal), normal)
    return np.stack([np.dot(projected - origin, e1), np.dot(projected - origin, e2)], axis=1)


def remove_single_self_intersection(polygon, points2d, n_from_a):
    """If the 2-D polygon crosses itself exactly once, delete one vertex of a crossing edge.

    The deleted vertex is chosen as in the original: take the arc (A or B) with fewer crossing-edge
    endpoints and remove the other endpoint of the crossing edge at that arc. More than one crossing is
    not handled (the original's TODO); the polygon is then returned unchanged.
    """
    loop = LinearRing(points2d)
    if loop.is_simple:
        return polygon
    segments = [LineString(loop.coords[i:i + 2]) for i in range(len(loop.coords) - 1)]
    crossings = [(s1, s2) for s1, s2 in combinations(segments, 2) if s1.intersects(s2) and not s1.touches(s2)]
    if len(crossings) != 1:
        return polygon

    seg1, seg2 = crossings[0]
    edge1 = (common.find_point_index(points2d, seg1.coords[0]), common.find_point_index(points2d, seg1.coords[-1]))
    edge2 = (common.find_point_index(points2d, seg2.coords[0]), common.find_point_index(points2d, seg2.coords[-1]))
    endpoints = list(edge1) + list(edge2)
    on_a = [i for i in endpoints if i < n_from_a]
    on_b = [i for i in endpoints if i >= n_from_a]
    candidates = on_a if len(on_a) < 2 else on_b
    if not candidates:          # the original code crashed here (IndexError); leave the polygon unchanged
        return polygon
    chosen = candidates[0]
    to_remove = None
    for edge in (edge1, edge2):             # the last crossing edge containing `chosen` decides (as original)
        if chosen in edge:
            to_remove = edge[1] if chosen == edge[0] else edge[0]
    return np.delete(polygon, to_remove, axis=0)


def triangulate_polygon(points2d):
    """Constrained Delaunay triangulation of a closed 2-D polygon (Shewchuk's Triangle, 'p' switch)."""
    n = len(points2d)
    segments = [[i, i + 1] for i in range(n - 1)] + [[n - 1, 0]]
    return tr.triangulate({"vertices": points2d, "segments": segments}, "p").get("triangles", None)


def stitch_crack(loop_a, loop_b, boundary_points, boundary_normals, neighbours):
    """Mesh that fills the crack between two boundary loops: (points, faces), or None if not possible."""
    crack, crack_a, crack_b = find_crack_points(loop_a, loop_b, boundary_points, neighbours)
    if len(crack) < 1:
        return None
    path_a = find_path_through_target(loop_a, crack_a)
    path_b = find_path_through_target(loop_b, crack_b)
    if len(path_a) == 0 or len(path_b) == 0:
        return None

    polygon, n_from_a = build_crack_polygon(path_a, path_b, boundary_points)
    # projection plane: through the polygon centroid, perpendicular to the mean normal of the crack points
    centroid = np.mean(polygon, axis=0)
    mean_normal = np.mean(boundary_normals[crack], axis=0)
    points2d = project_points_to_plane(polygon, centroid, mean_normal)

    polygon = remove_single_self_intersection(polygon, points2d, n_from_a)
    points2d = project_points_to_plane(polygon, centroid, mean_normal)   # same plane as before
    faces = triangulate_polygon(points2d)
    if faces is None or not LinearRing(points2d).is_simple:
        return None
    return polygon, faces


# ---------------------------------------------------------------- 5. merge

def merge_meshes(meshes):
    """Concatenate (points, faces) meshes and clean up: weld equal vertices, drop duplicate/degenerate faces
    and unused vertices (trimesh)."""
    combined = trimesh.util.concatenate([trimesh.Trimesh(vertices=p, faces=f, process=False) for p, f in meshes])
    combined.merge_vertices()
    combined.update_faces(combined.unique_faces())
    combined.update_faces(combined.nondegenerate_faces())
    combined.remove_unreferenced_vertices()
    return common.make_mesh(combined.vertices, combined.faces)


# ---------------------------------------------------------------- entry function

def fix_cracks(patches, bbox_scale=1.4, k=5):
    """Fill the cracks between the patch meshes and merge everything into one mesh.

    `patches` is the output of meshing.mesh_segments (all patches in one mesh, with point data "Normals").
    """
    boundary_points, edges = find_boundary_points(patches)
    if len(boundary_points) < k:                       # (almost) no boundary: nothing to stitch
        return merge_meshes([(patches.points, common.get_faces(patches))])
    boundary_normals = common.lookup_normals(boundary_points, patches.points, patches["Normals"])
    loops = find_boundary_loops(boundary_points, edges)
    neighbours = find_nearest_neighbours(boundary_points, k)

    crack_meshes = []
    for i, j in find_neighbouring_loops(loops, boundary_points, bbox_scale):
        crack_mesh = stitch_crack(loops[i], loops[j], boundary_points, boundary_normals, neighbours)
        if crack_mesh is not None:
            crack_meshes.append(crack_mesh)

    return merge_meshes([(patches.points, common.get_faces(patches))] + crack_meshes)
