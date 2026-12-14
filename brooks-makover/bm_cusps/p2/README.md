# Isoparametric P2 elements for the truncated cusped problem (Sec. 6.6)

Additive to `bmsurf.py` and `bmfem.py`; the production P1 code is unchanged. Run from `bm_cusps/`. Needs numpy, scipy and triangle.

| File | Purpose |
|---|---|
| `bmp2.py` | Fixed-domain mesh `build_mesh_fixed`: cusps cut exactly at Y_c = k_c/L0, Dirichlet horocycle at Y_c e^{T_ext}. Also `p2_enrich`, which places mid-nodes exactly on the central horocycle arcs and handles the zero-angle corners; `assemble_p2` (isoparametric stiffness, mass with density 1/y^2); `assemble_p1` on the same mesh; and `dirichlet_spectrum`, a shift-invert slicer with an inertia completeness check. |
| `test_annulus.py` | Exact test on the cusp annulus. lambda_n = 1/4 + (n pi/2)^2; P2 error falls by a factor of 16 per halving, P1 by 4. |
| `test_rates.py` | P1 vs P2 on the seed-12 fixed domain, errors by eigenvalue index against P2 at h = 0.06. Writes `rates_s12.json`; takes about 20 min. |
| `p2_spectrum.py` | Spectrum in the `bm-relative-dirichlet-v1` schema, readable by the decoders, with an inertia certificate for the discrete problem. |
| `p2_decoder_test.py` | Dual filters (P2 error model) on the P2 pair seed 12 / 5946, T_ext = 7, h = 0.12 and 0.08, with Richardson extrapolation in h^4. |
| `results/` | The four P2 spectra (all complete by inertia) and `p2_decoder_test.json`. |

## Geometry notes

- **Corner strips and extensions.** Edges are straight in the corner chart, and neighbours are glued by translations, so straight mid-nodes are exact.
- **Central regions (chart T).** The boundary arcs are horocycles. Their mid-nodes are placed at the exact image of the strip-side midpoint, with a quadratic element map.
- **Zero-angle corners.** The three height-1 horocycles of an ideal triangle are mutually tangent, so each central region has three zero-angle corners (the 21 edge midpoints). Edges at these points keep chord midpoints. So does any central element whose quadratic map fails a positivity check; that is about one sliver per triangle, from h = 0.08 on.
- **Convergence.** High eigenvalues converge like h^4. The lowest ones converge slightly more slowly because of the chord geometry in the horns, with errors below 1e-4.

## Cluster

`../inverse/slepc_spectrum.py --element P2` uses this discretisation with SLEPc spectrum slicing and a MUMPS inertia certificate. `../inverse/slurm/slepc_calibration.sbatch` covers it in tasks 5-8 (P2 at h = 0.06 and 0.04, lambda <= 1600). Those runs are meant to measure the non-common error floor that decides whether trace 7 is reachable (Sec. 6.6).
