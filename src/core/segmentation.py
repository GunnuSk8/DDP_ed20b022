"""Stage 1: split the surface points into patches by clustering position + scaled normal.

Each point gets a 6-D feature [x, y, z, s*nx, s*ny, s*nz], where s scales the normals to the same
range as the positions. Points that are close AND face the same way end up in the same patch.
"""
import matplotlib.pyplot as plt
import numpy as np
import pyvista as pv
from sklearn.cluster import (AffinityPropagation, AgglomerativeClustering, Birch, MeanShift,
                             SpectralClustering, estimate_bandwidth)
from sklearn.metrics import calinski_harabasz_score, davies_bouldin_score, silhouette_score

from . import common


# ---------------------------------------------------------------- features

def normal_scale_ratio(points, normals):
    """Bounding-box diagonal of the points divided by that of the normals."""
    return common.bbox_diagonal(points) / common.bbox_diagonal(normals)


def build_features(points, normals):
    """(N, 6) features: positions next to normals scaled by `normal_scale_ratio`."""
    return np.hstack([points, normals * normal_scale_ratio(points, normals)])


# ---------------------------------------------------------------- clustering methods (each returns labels)

def cluster_meanshift(features, quantile=0.01):
    """MeanShift with a bandwidth estimated from the data."""
    return _fit_meanshift(features, quantile).labels_


def cluster_agglomerative(features, n_clusters=None, linkage="ward"):
    """Agglomerative clustering. By default uses as many clusters as MeanShift finds (as the original code)."""
    if n_clusters is None:
        n_clusters = len(_fit_meanshift(features).cluster_centers_)
    return AgglomerativeClustering(n_clusters=n_clusters, linkage=linkage).fit_predict(features)


def cluster_spectral(features, n_clusters=75, affinity="nearest_neighbors", random_state=42):
    """Spectral clustering on a k-nearest-neighbour graph."""
    return SpectralClustering(n_clusters=n_clusters, affinity=affinity,
                              random_state=random_state).fit_predict(features)


def cluster_affinity_propagation(features, random_state=42):
    """Affinity Propagation (chooses the number of clusters itself)."""
    return AffinityPropagation(random_state=random_state).fit(features).labels_


def cluster_birch(features, threshold=0.05, n_clusters=75):
    """Birch clustering."""
    birch = Birch(threshold=threshold, n_clusters=n_clusters).fit(features)
    return birch.predict(features)


def _fit_meanshift(features, quantile=0.01):
    bandwidth = estimate_bandwidth(features, quantile=quantile, n_samples=len(features))
    return MeanShift(bandwidth=bandwidth, bin_seeding=True).fit(features)


CLUSTERING_METHODS = {
    "meanshift": cluster_meanshift,
    "agglomerative": cluster_agglomerative,
    "spectral": cluster_spectral,
    "affinity_propagation": cluster_affinity_propagation,
    "birch": cluster_birch,
}


# ---------------------------------------------------------------- quality measures

def normal_variance_per_cluster(normals, labels):
    """Per cluster: length of the per-axis variance of its normals (lower = flatter patch)."""
    return np.array([np.linalg.norm(np.var(normals[labels == label], axis=0)) for label in np.unique(labels)])


def clustering_scores(features, labels):
    """Silhouette (higher better), Calinski-Harabasz (higher better), Davies-Bouldin (lower better), count."""
    return {
        "silhouette": silhouette_score(features, labels),
        "calinski_harabasz": calinski_harabasz_score(features, labels),
        "davies_bouldin": davies_bouldin_score(features, labels),
        "n_clusters": len(np.unique(labels)),
    }


def compare_methods(mesh, methods=tuple(CLUSTERING_METHODS)):
    """Run several clustering methods on one mesh. Returns {method: {"labels", "normal_variance", scores...}}."""
    points = np.asarray(mesh.points)
    normals = common.compute_vertex_normals(mesh)
    features = build_features(points, normals)
    results = {}
    for method in methods:
        labels = CLUSTERING_METHODS[method](features)
        results[method] = {"labels": labels, "normal_variance": normal_variance_per_cluster(normals, labels),
                           **clustering_scores(features, labels)}
    return results


def plot_comparison(results):
    """Bar charts of the scores of `compare_methods`, plus the normal variance per cluster of each method."""
    methods = list(results)
    fig, axes = plt.subplots(1, 4, figsize=(20, 4))
    for ax, score in zip(axes, ["silhouette", "calinski_harabasz", "davies_bouldin", "n_clusters"]):
        ax.bar(methods, [results[m][score] for m in methods])
        ax.set_title(score)
        ax.tick_params(axis="x", rotation=45)
    fig, axes = plt.subplots(1, len(methods), figsize=(5 * len(methods), 3), squeeze=False)
    for ax, method in zip(axes[0], methods):
        ax.bar(range(len(results[method]["normal_variance"])), results[method]["normal_variance"])
        ax.set_title(f"normal variance per cluster: {method}")
    plt.show()


# ---------------------------------------------------------------- entry function

def segment(mesh, method="birch", **params):
    """Segment the vertices of `mesh` into patches.

    Returns a point cloud (pyvista PolyData) with point data "Normals" and "segment_id".
    `params` are passed to the clustering function (e.g. threshold=0.05, n_clusters=75 for Birch).
    """
    points = np.asarray(mesh.points, dtype=np.float64)
    normals = common.compute_vertex_normals(mesh)
    labels = CLUSTERING_METHODS[method](build_features(points, normals), **params)

    cloud = pv.PolyData(points)
    cloud["Normals"] = normals
    cloud["segment_id"] = np.asarray(labels, dtype=np.int64)
    return cloud
