# TODO

- [x] Release build of the meshing executable — now `src/core/Cpp_Executables/open_surface_reconstruction.exe` (+ `611_Union`, `hole_filling_example_LCC`, `self_intersections_example`)
- [x] Steps to install CGAL and build the executables — see the header of `src/cpp/CMakeLists.txt` (vcpkg: `cgal` 5.6.1, `libigl[cgal]` 2.5.0, `eigen3`)
- [x] C++ source code for the executables — `src/cpp/`
- [x] CMake for the C++ code — `src/cpp/CMakeLists.txt`
- [ ] Delete unused conda envs (needs **admin** PowerShell — `C:\anaconda3` is an all-users install): `conda env remove -n <name> -y` for `neural-mesh-simplification`, `experimentEnv`, `webEnv`, `fastApiEnv`, then `conda clean -a -y` (23 GB pkgs cache). Specs backed up in `C:\Users\Guneet Khalsa\conda_env_backups\`
- [ ] Normalise the test meshes in `test_data/` (e.g. to a unit bounding box) — Birch `threshold=0.05`, CGAL `max_facet_size=4` and the point-matching tolerances are absolute values tuned for `combined_mesh.ply` (e.g. `berger_anchor` runs Birch out of memory: ~750k subclusters)
- [ ] Crack stitching produces non-manifold edges (heart: 22) and self-intersections (the original `merged_crack_mesh.stl` has them too); `hole_filling_example_LCC` crashes (access violation) on such meshes — on the heart it happens to work. Fix in `fixing_cracks.py`, or repair the mesh before hole filling
- [ ] CGAL meshing (`open_surface_reconstruction`) is not deterministic run to run: same vertices and face counts, but different triangles in ~1/3 of patches → crack-fixed face count varies (heart: 14485–14506). Decide whether results need fixed seeds/repeats
