# Other approaches – sources

Everything in `other_approaches/` except this file is gitignored (third-party code, weights, several GB, mixed licences).
Downloaded 2026-11-30. Repos are shallow clones (`git clone --depth 1`); the commit is the one checked out.
Setup and runs since then: see `SETUP_LOG.md` (setup), `TESTING_STATUS.md` (what runs), `UPSTREAM_ISSUES.md` (repo bugs).

## Reconstruction

| Folder | Source | Commit | Licence | Weights (location) |
|---|---|---|---|---|
| classical/PoissonRecon | github.com/mkazhdan/PoissonRecon | e4e4698 | MIT | n/a |
| classical/PowerCrust | cs.ucdavis.edu/~amenta/powercrust.tar.gz | tarball | GPL | n/a |
| classical/DelaunaySculpting_Shapehull | github.com/jijup/Shapehull | 3a01ab8 | none stated | n/a — **Windows exe only, not run** |
| neural_per_shape/IGR | github.com/amosgropp/IGR | a2e43af | none stated | per-shape, none needed |
| neural_per_shape/SIREN | github.com/vsitzmann/siren | 4df34ba | MIT | per-shape, none needed |
| neural_per_shape/NeuralPull | github.com/mabaorui/NeuralPull | c093a52 | custom (LICENSE.md) | per-shape, none needed |
| neural_per_shape/NeuralPull_Pytorch | github.com/mabaorui/NeuralPull-Pytorch (authors' official PyTorch port; **this is the one run**, original is TF1) | f4645aa | see repo | per-shape, none needed |
| neural_per_shape/FCP | github.com/chenchao15/FCP | 312fb90 | MIT | **repo has no code yet (README + figure only)** |
| neural_feedforward/ShapeAsPoints | github.com/autonomousvision/shape_as_points | a094733 | MIT | `pretrained/ours_{noise_005,noise_025,outlier_1x,3x,5x,7x}.pt` (from S3) |
| neural_feedforward/Points2Surf | github.com/ErlerPhilipp/points2surf | 1ecb4e3 | MIT | `models/` (vanilla + max, from TU Wien) |
| neural_feedforward/PPSurf | github.com/cg-tuwien/ppsurf | 0784bd0 | MIT | `models/` (ppsurf_50nn, from TU Wien) |
| neural_feedforward/POCO | github.com/valeoai/POCO | 7f85ace | Apache-2.0 | `results/` (ShapeNet_3k, ShapeNet_3k_normals, SyntheticRooms_10k, ABC_3k, ABC_10k; GitHub release v0.0.0) |
| neural_feedforward/NKSR | github.com/nv-tlabs/nksr | e403368 | NVIDIA licence | `checkpoints/{ks,carla,p2s,snet-n3k-wnormal,snet-n3k-wonormal}.pth` (Hugging Face heiwang1997/nksr-checkpoints) — **Linux + CUDA only** |
| neural_feedforward/ConvONet | github.com/autonomousvision/convolutional_occupancy_networks | 838bea5 | MIT | `pretrained/{pointcloud,pointcloud_crop,voxel}/*.pt` (all 15, from S3) |
| neural_feedforward/DGNN | github.com/raphaelsulzer/dgnn | 2652080 | MIT | included in repo: `data/models/{kf96,modelnet}/model_best.ptm` |
| neural_triangulation/PointTriNet | github.com/nmwsharp/learned-triangulation | 12d970d | MIT | included in repo: `saved_models/model_state_dict.pth` |
| neural_triangulation/CircNet | github.com/EnyaHermite/CircNet | bd62b44 | none stated | **no weights found** (README refers to `--ckpt_epoch=80` but none provided) |
| neural_triangulation/DSE_Meshing | github.com/mrakotosaon/dse-meshing | 51bd45f | **CC BY-NC 4.0** | `data/pretrained_models/{pretrained_classifier,pretrained_logmap}` (from nuage.lix.polytechnique.fr). Clone needs `core.longpaths=true` on Windows |
| neural_triangulation/VoroMesh | github.com/nissmar/VoroMesh | 53673d0 | MIT | `weights/*.pkl` (Google Drive) + `optimized_models/direct_optimization_thingi32/` |
| sharp_cad/NDC | github.com/czq142857/NDC | 9054e20 | MIT | `weights/*.pth` (8 files) + `examples/` (Google Drive weights_examples.7z) |
| sharp_cad/NMC | github.com/czq142857/NMC | 4c8bf49 | MIT | `weights/1..6_NMC_*` (Google Drive weights.7z) |
| sharp_cad/NeurCADRecon | github.com/QiujieDong/NeurCADRecon | 794a102 | MIT | per-shape, none needed |
| segment_based/Point2CAD | github.com/prs-eth/point2cad | 81e15bf | Apache-2.0 | included in repo: `point2cad/logs/pretrained_models/{parsenet,parsenet_no_normals}.pth` (ParseNet segmentation) |
| segment_based/ParseNet | github.com/Hippogriff/parsenet-codebase | 223ed93 | none stated | use the ParseNet weights inside Point2CAD (the UMass weight URL no longer resolves) |
| segment_based/PolyFit | github.com/LiangliangNan/PolyFit | f4902cb | GPL | n/a |

## Simplification

| Folder | Source | Commit | Licence | Weights |
|---|---|---|---|---|
| simplification/ProbabilisticQuadrics | github.com/Philip-Trettner/probabilistic-quadrics | 0f742cc | MIT | n/a |
| simplification/InstantMeshes | github.com/wjakob/instant-meshes | 7b31608 | custom (LICENSE.txt) | n/a |
| simplification/NeuralMeshSimplification_unofficial | github.com/martinnormark/neural-mesh-simplification | 2ada791 | MIT | **none — must train** (unofficial re-implementation of Potamias et al. CVPR 2022) |

## Library methods (no download needed)

| Method | Where |
|---|---|
| Ball Pivoting | Open3D `create_from_point_cloud_ball_pivoting`; pymeshlab `generate_surface_reconstruction_ball_pivoting` |
| Screened Poisson | PoissonRecon (above); Open3D `create_from_point_cloud_poisson`; pymeshlab `generate_surface_reconstruction_screened_poisson` |
| Alpha shapes | Open3D `create_from_point_cloud_alpha_shape`; CGAL |
| Advancing Front, Scale-Space | CGAL (C++) — see TODO.md |
| BallMerge | CGAL package `Ball_merge_surface_reconstruction` (check it is in a CGAL release) |
| RIMLS, APSS | pymeshlab `generate_marching_cubes_rimls`, `generate_marching_cubes_apss` |
| VSA | CGAL `Surface_mesh_approximation` |
| RANSAC shape detection | CGAL `Shape_detection` |
| QEM | pymeshlab `meshing_decimation_quadric_edge_collapse`; Open3D `simplify_quadric_decimation` |
| Lindstrom–Turk | CGAL `Surface_mesh_simplification` |
| Vertex clustering | Open3D `simplify_vertex_clustering`; pymeshlab |
| Isotropic remeshing | pymeshlab `meshing_isotropic_explicit_remeshing`; CGAL |

## Binaries / wheels downloaded (not built)
| What | Source | Used for |
|---|---|---|
| `AdaptiveSolvers.x64.zip` (PoissonRecon v18.76) | Kazhdan's site (cs.jhu.edu/~misha/Code/PoissonRecon) | Screened Poisson exe |
| `instant-meshes-windows.zip` | github.com/wjakob/instant-meshes (README download link) | Instant Meshes exe |
| `polyfit-1.6.0-cp310-cp310-win_amd64.whl` | github.com/LiangliangNan/PolyFit release v1.6.0 | PolyFit (thesis_env) |
| `pymesh2-0.3-cp37-cp37m-linux_x86_64.whl` | github.com/PyMesh/PyMesh release v0.3 | Point2CAD env `p2c` (instead of building PyMesh) |
| `tensorflow-gpu==1.15.5` + conda-forge `cudatoolkit=10.0`, `cudnn=7.6` | PyPI / conda-forge | DSE Meshing env `dse` |

## Not available
- No code found: Lightweight Mesh Reconstruction (CVPR 2025), Primitive Assembly (ICCV 2023), STITCH, Simplifying Textured Meshes in the Wild (TOG 2025), Neural Progressive Meshes, NoKSR, NePM, SFSP-QEM, GNN-guided QEM, MPU, RBF, Zippering, Progressive Meshes.
- FCP: repo exists but contains no code.
- Tight Cocone: binaries from Dey's Cocone page; download area may require an access request — get manually.
