"""The whole pipeline on one test mesh: segment -> mesh patches -> fix cracks -> fill holes."""
from . import common, cpp_tools, fixing_cracks, meshing, segmentation


def run_pipeline(mesh_index=0, segmentation_params=None, meshing_params=None, save=True):
    """Run all stages on test mesh `mesh_index` (0 = heart).

    segmentation_params: passed to segmentation.segment (e.g. {"method": "birch", "threshold": 0.05}).
    meshing_params:      passed to meshing.mesh_segments (e.g. {"method": "scale_space"}).
    With save=True every stage is written to src/outputs/<mesh name>/ as .vtk.
    Returns {stage name: mesh}.
    """
    name, mesh = common.load_test_mesh(mesh_index)
    stages = {"input": mesh}
    stages["segmented"] = segmentation.segment(mesh, **(segmentation_params or {}))
    stages["patches"] = meshing.mesh_segments(stages["segmented"], **(meshing_params or {}))
    stages["cracks_fixed"] = fixing_cracks.fix_cracks(stages["patches"])
    stages["final"] = cpp_tools.fill_holes(stages["cracks_fixed"])
    if stages["final"] is None:
        print("hole filling failed: the final mesh is the crack-fixed mesh")
        stages["final"] = stages["cracks_fixed"]

    print(f"{name}: {stages['final'].n_points} vertices, {stages['final'].n_cells} faces, "
          f"self-intersecting: {cpp_tools.is_self_intersecting(stages['final'])}")
    if save:
        folder = common.output_dir(name)
        for stage in ["segmented", "patches", "cracks_fixed", "final"]:
            common.save_mesh(stages[stage], folder / f"{stage}.vtk")
    return stages
