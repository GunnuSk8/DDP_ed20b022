# Evaluation plan

Baselines to compare against, whether code / pretrained weights exist, and the metrics.

Legend
- Verified: checked by web search (Nov 2026). Unverified: from memory, check before relying on it.
- Weights: `pretrained` = usable checkpoints released; `per-shape` = optimised per input, no training needed;
  `retrain` = no weights found, must train yourself; `n/a` = not a learned method.
- ★ = priority baseline.

## A. Surface reconstruction

### A1. Classical, interpolating
| | Method | Code | Weights | Checked |
|---|---|---|---|---|
| ★ | Ball Pivoting (Bernardini 1999) | Open3D, MeshLab/pymeshlab | n/a | Unverified |
| ★ | Advancing Front, whole cloud (Cohen-Steiner & Da 2004) | CGAL | n/a | Unverified |
| ★ | Scale-Space, whole cloud (Digne 2011) | CGAL | n/a | Unverified |
| ★ | Power Crust (Amenta 2001) | Amenta's original C code | n/a | Unverified |
| ★ | Tight Cocone (Dey & Goswami 2003) | Binaries from Dey's Cocone page (download area may need access request) | n/a | Verified (page) |
| ★ | Delaunay Sculpting (Peethambaran & Muthuganapathy 2015) | Executable only: github.com/jijup/Shapehull | n/a | Verified |
| ★ | BallMerge (Parakkat et al. 2024) | CGAL package `Ball_merge_surface_reconstruction` (docs from CGAL PR 8048; confirm it is in a release) | n/a | Verified |
|   | Alpha shapes | CGAL, Open3D | n/a | Unverified |

### A2. Classical, implicit
| | Method | Code | Weights | Checked |
|---|---|---|---|---|
| ★ | Screened Poisson (Kazhdan & Hoppe 2013) | github.com/mkazhdan/PoissonRecon, Open3D, pymeshlab | n/a | Unverified |
|   | Poisson w/ envelope constraints (Kazhdan et al. 2020) | PoissonRecon repo | n/a | Unverified |
| ★ | RIMLS (Öztireli 2009) | MeshLab/pymeshlab | n/a | Unverified |
|   | APSS | MeshLab/pymeshlab | n/a | Unverified |
|   | MPU (Ohtake 2003) | No maintained implementation known | n/a | Unverified |
|   | RBF | No standard open implementation | n/a | Unverified |

### A3. Segment-then-reconstruct (closest prior work)
| | Method | Code | Weights | Checked |
|---|---|---|---|---|
| ★ | Variational Shape Approximation (Cohen-Steiner et al. 2004) | CGAL `Surface_mesh_approximation` | n/a | Unverified |
| ★ | Point2CAD (CVPR 2024) | github.com/prs-eth/point2cad | Needs a segmentation net (ParseNet/HPNet); pretrained ParseNet weights referenced in repo | Verified (partly) |
|   | Primitive Assembly (ICCV 2023) | Not found | n/a | Verified (not found) |
|   | PolyFit (2017) + RANSAC (Schnabel 2007) | CGAL; github.com/LiangliangNan/PolyFit | n/a | Unverified |
|   | Zippered meshes (Turk & Levoy 1994) | No official code | n/a | Unverified |

### A4. Neural, per-shape optimisation
| | Method | Code | Weights | Checked |
|---|---|---|---|---|
| ★ | IGR (Gropp 2020) | github.com/amosgropp/IGR | per-shape | Unverified |
| ★ | SIREN (Sitzmann 2020) | github.com/vsitzmann/siren | per-shape | Unverified |
|   | Neural-Pull (Ma 2021) | github.com/mabaorui/NeuralPull | per-shape | Unverified |
|   | STITCH (2024) | Not found | per-shape | Verified (not found) |
|   | FCP – Frequency Consolidation Priors (AAAI 2025) | github.com/chenchao15/FCP | pretrained | Verified |

### A5. Neural, feed-forward (trained on datasets)
| | Method | Code | Weights | Checked |
|---|---|---|---|---|
| ★ | Shape As Points (2021) | github.com/autonomousvision/shape_as_points | pretrained (learned variant); optimisation variant per-shape | Unverified |
| ★ | Points2Surf (2020) | github.com/ErlerPhilipp/points2surf | pretrained (download script) | Code verified, weights unverified |
| ★ | PPSurf (2024) | github.com/cg-tuwien/ppsurf | pretrained | Code verified, weights unverified |
| ★ | POCO (CVPR 2022) | github.com/valeoai/POCO | pretrained | Verified |
| ★ | NKSR (2023) | github.com/nv-tlabs/nksr | pretrained ("kitchen-sink"); Linux + CUDA | Verified |
|   | NoKSR (2025) | Project page theialab.github.io/noksr; code not confirmed | unknown | Verified (not confirmed) |
|   | ConvONet (2020) | github.com/autonomousvision/convolutional_occupancy_networks | pretrained | Unverified |
|   | DGNN (Sulzer) | github.com/raphaelsulzer/dgnn | unknown | Unverified |

### A6. Neural, interpolating triangulation
| | Method | Code | Weights | Checked |
|---|---|---|---|---|
| ★ | PointTriNet (ECCV 2020) | github.com/nmwsharp/learned-triangulation | pretrained (`saved_models/`) | Verified |
| ★ | CircNet (ICLR 2023) | github.com/EnyaHermite/CircNet (older: Ruitao-L/CircNet) | authors state trained models are provided | Verified (URL uncertain) |
|   | DSE Meshing (CVPR 2021) | github.com/mrakotosaon/dse-meshing (TF 1.15, CC BY-NC) | pretrained | Verified |
|   | VoroMesh (ICCV 2023) | github.com/nissmar/VoroMesh | pretrained / optimised models | Verified |

### A7. Sharp features / CAD
| | Method | Code | Weights | Checked |
|---|---|---|---|---|
| ★ | Neural Dual Contouring (2022) | github.com/czq142857/NDC | pretrained | Unverified |
|   | Neural Marching Cubes (2021) | github.com/czq142857/NMC | pretrained | Unverified |
|   | NeurCADRecon (SIGGRAPH 2024) | github.com/QiujieDong/NeurCADRecon | per-shape (self-supervised) | Verified |

### A8. Lightweight / adaptive mesh from points (direct competitor to the "ideal mesh" claim)
| | Method | Code | Weights | Checked |
|---|---|---|---|---|
| ★ | High-Fidelity Lightweight Mesh Reconstruction (CVPR 2025) | Not found | unknown | Verified (not found) |

## B. Simplification

### B1. Classical
| | Method | Code | Weights | Checked |
|---|---|---|---|---|
| ★ | QEM (Garland & Heckbert 1997) | pymeshlab, Open3D, CGAL | n/a | Unverified |
| ★ | Lindstrom–Turk (1998) | CGAL `Surface_mesh_simplification` | n/a | Unverified |
|   | Probabilistic Quadrics (Trettner & Kobbelt 2020) | github.com/Philip-Trettner/probabilistic-quadrics | n/a | Unverified |
|   | Vertex clustering (Rossignac & Borrel 1993) | Open3D, pymeshlab | n/a | Unverified |
|   | Progressive Meshes (Hoppe 1996) | No official code | n/a | Unverified |
| ★ | VSA as simplification | CGAL `Surface_mesh_approximation` | n/a | Unverified |
|   | Simplifying Textured Triangle Meshes in the Wild (TOG 2025) | Not found | n/a | Verified (not found) |

### B2. Remeshing
| | Method | Code | Weights | Checked |
|---|---|---|---|---|
| ★ | Isotropic / adaptive remeshing (Botsch & Kobbelt 2004) | CGAL, pymeshlab | n/a | Unverified |
|   | Instant Meshes (Jakob 2015) | github.com/wjakob/instant-meshes | n/a | Unverified |

### B3. Neural
| | Method | Code | Weights | Checked |
|---|---|---|---|---|
| ★ | Neural Mesh Simplification (CVPR 2022) | No official code; unofficial github.com/martinnormark/neural-mesh-simplification | retrain (no official weights) | Verified |
|   | Neural Progressive Meshes (SIGGRAPH 2023) | Not confirmed (project page neural-progressive-meshes.github.io) | unknown | Verified (not confirmed) |
|   | NePM (2024) | Not found | retrain | Verified (not found) |
|   | SFSP-QEM (2025) | Not found | retrain | Verified (not found) |
|   | GNN-guided QEM (MDPI) | Not found | retrain | Verified (not found) |

## C. Pipeline baselines (fairest comparison for the full method)
- ★ Screened Poisson → QEM, at the same face count
- ★ Scale-Space (whole cloud) → QEM, at the same face count
- RIMLS → QEM; PPSurf/NKSR → QEM
- VSA; Lightweight Mesh (A8)

## D. Metrics

Setup: normalise every mesh to a unit bounding box; compute distances on ~100k points sampled per surface.

1. Accuracy vs ground truth
   - Chamfer distance (L1, L2)
   - Hausdorff distance (max, 95th percentile)
   - Normal consistency
   - F-score at τ = 0.5% and 1% of the bbox diagonal
2. Interpolation (core claim)
   - Distance from input points to the output surface (mean, max)
   - % of input points that are output vertices
3. Sharp features
   - Edge Chamfer Distance (ECD), Edge F-score (as in NDC)
   - % of ground-truth feature edges recovered
4. Validity
   - Watertight (number of boundary edges)
   - Manifold (non-manifold edges / vertices)
   - Self-intersections
   - Number of connected components
   - Correct genus / Euler characteristic
   - Consistent face orientation
5. Triangle quality
   - Min-angle and aspect-ratio distributions
   - % of triangles with min angle < 10°
   - Vertex valence
6. Compactness / simplification
   - Error vs face-count curves (50%, 10%, 1%)
   - Error at a fixed face count; face count at a fixed error
7. Efficiency
   - Runtime, peak memory
   - Scaling with number of points
   - Parallel speed-up from per-patch meshing
8. Robustness
   - Sensitivity to parameters (cluster count, Birch threshold, `max_facet_size`)
   - Sampling density (Famous sparse / dense / noise-free)
   - Noise (Famous extra_noisy) — only to show where the method breaks

Data: Famous noise-free, Berger (reconbench), Jacobson and Keenan meshes, ABC CAD models (sharp features).
Benchmark code with baselines: github.com/raphaelsulzer/dsr-benchmark, github.com/Gorilla-Lab-SCUT/SCUTSurface-code.
