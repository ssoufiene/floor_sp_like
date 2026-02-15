Reimplementation of the Floor-SP pipeline for **floor plan reconstruction from point cloud density images**. Given a density image (and optional surface normals), the system detects rooms and outputs vectorized, Manhattan-regularized floor plan polygons.

## Pipeline

1. **Segmentation** (`segmentation/`) -- Mask R-CNN (ResNet-50 + FPN) adapted for 4-channel input (density + normals) to produce per-room instance masks and bounding boxes.
2. **Corner & Edge Detection** (`corner_edge_net/`) -- Two-headed DRN-D-22 encoder-decoder that predicts corner existence/direction maps and edge existence/direction maps from the density image.
3. **Graph Construction** (`graph_construction/`, steps 1-6) -- Vectorizes predicted corners via NMS, builds a cost graph over candidate nodes using edge confidence, obstacle penalties, and Manhattan-direction priors (horizontal/vertical edges are strongly favored).
4. **Floor Reconstruction** (`floor_reconstruction/`) -- Finds source/sink diagonal per room, runs side-constrained Dijkstra to extract minimum-cost cycles, then refines polygons , orthogonalization, and Shapely-based overlap/gap resolution across rooms.
