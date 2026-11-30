# TODO

- [ ] Release build of `cgalOpenSurfaceReconstruction.exe` (current one in `executables/` is a Debug build and needs Visual Studio's debug runtime DLLs to run)
- [ ] Steps to install CGAL and build the executable
- [ ] Add the C++ source code that builds the executable
- [ ] CMake for the C++ code, with the source file path and the path to the CGAL library
- [ ] Delete unused conda envs (needs **admin** PowerShell — `C:\anaconda3` is an all-users install): `conda env remove -n <name> -y` for `neural-mesh-simplification`, `experimentEnv`, `webEnv`, `fastApiEnv`, then `conda clean -a -y` (23 GB pkgs cache). Specs backed up in `C:\Users\Guneet Khalsa\conda_env_backups\`
- [ ] Normalise the test meshes in `test_data/` (e.g. to a unit bounding box) — Birch `threshold=0.05`, CGAL `max_facet_size=4` and the point-matching tolerances are absolute values tuned for `combined_mesh.ply`
