# Cusp neighbourhoods with their hyperbolic metric (Sec. 2.3, Fig. 4)

`cusp_mesh_embedding.py` embeds the three cusp neighbourhoods {1 <= y <= k} (k = 24, 14, 4) of the worked
example in R^3 by mesh embedding (Lander, Löffelholz, Taha, Trettel, Wienhard, arXiv:2609.06766, p. 4):
exact hyperbolic edge lengths as rest lengths of a spring energy with short-range repulsion, plus bend
springs across each edge (also with exact hyperbolic targets) against mesh-scale crumpling.

    python cusp_mesh_embedding.py      # ~5 min; numpy, scipy, matplotlib

Outputs: `cusp_neighbourhoods_mesh_embedding.png` (the figure), `cusp_k24.obj`, `cusp_k14.obj`, `cusp_k4.obj`
(meshes for rendering or 3D printing), `cusp_mesh_embedding.npz` (vertices, triangles, chart coordinates,
edge-length errors).

Expected console output: edge-length error rms 2.0e-03 / 2.0e-04 / 2.5e-04 for k = 24 / 14 / 4, median
dihedral angle about 5.5 degrees. A horocycle can be a round circle of a surface of revolution only if its
length is at most 2*pi; the k = 14 and k = 24 neighbourhoods ruffle above that length, the k = 4 neighbourhood
is a piece of the pseudosphere.
