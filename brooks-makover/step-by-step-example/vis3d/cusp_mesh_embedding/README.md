# Cusp neighbourhoods with their hyperbolic metric (Sec. 2.3, Fig. 4)

`cusp_mesh_embedding.py` embeds the three cusp neighbourhoods (k = 24, 14, 4) of the worked example in R^3 by
mesh embedding (Lander, Löffelholtz, Taha, Trettel, Wienhard, arXiv:2609.06766, p. 4): exact hyperbolic edge
lengths as rest lengths of a spring energy with short-range repulsion, plus bend springs across each edge
(also with exact hyperbolic targets) against mesh-scale crumpling.

The mesh runs from y = 1 up to y = 4k. The figure colours the cusp neighbourhood 1 <= y <= k, marks the
truncation horocycle y = k of Sec. 3.1 (length 1) in red and draws the removed part k < y <= 4k in grey.
The start is a surface of revolution with the true horocycle lengths: the pseudosphere where that is possible
(length <= 2*pi) and a cone opening downwards (slope `DROOP` = 1.2) beyond it, so that the frill ruffles below
the horn. With a flat start (`DROOP = 0`) the k = 24 frill curls up around the horn and hides the red ring;
both are local minima of the same energy.

    python cusp_mesh_embedding.py      # ~4 min; numpy, scipy, matplotlib

Outputs: `cusp_neighbourhoods_mesh_embedding.png` (the figure, 6.5 in wide), `cusp_k24.obj`, `cusp_k14.obj`,
`cusp_k4.obj` (meshes for rendering or 3D printing), `cusp_mesh_embedding.npz` (vertices, triangles, chart
coordinates, edge-length errors).

Expected console output: for y <= k, edge-length error rms 2.4e-04 / 2.3e-04 / 2.6e-04 for k = 24 / 14 / 4
(max 1.4e-03), median dihedral angle about 5.8 degrees; in the grey tail, where the rings shrink to length 1/4,
the rms is 1-2e-02. A horocycle can be a round circle of a surface of revolution only if its length is at most
2*pi; the k = 14 and k = 24 neighbourhoods ruffle above exactly that length (panel d), the k = 4 neighbourhood
is a piece of the pseudosphere.
