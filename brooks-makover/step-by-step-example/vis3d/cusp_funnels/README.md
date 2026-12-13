# Cusp-funnel visualization of the genus-3 example (n = 7, seed = 12)

Builds Figure 2 of the step-by-step note directly from the ribbon data (sigma, tau).

1. **stage1_cut.py** – subdivides each of the 14 ideal triangles into a 10x10 grid, glues sides by tau
   (closed triangulation of the compactification, chi = -4, cusp vertices of degree 24/14/4), removes a
   grid neighbourhood of each cusp and cuts along three disjoint non-separating curves -> sphere with 9 holes.
2. **stage2_tutte.py** – Tutte (barycentric) embedding of the capped planar surface.
3. **stage3_layout.py** – inverse stereographic map + Moebius centring, then flip-free L-BFGS on a symmetric
   Dirichlet energy on the unit sphere; reference corner angle 2*pi/k at a cusp of length k (~10 min).
4. **stage4_assemble.py** – smooths the mouth curves, re-glues the three cuts with handle tubes (exact vertex
   correspondence), attaches one horn per cusp, traces the 21 ideal edges, asserts chi = -7 with 3 open
   ends (genus 3), exports OBJ/STL.
5. **stage5_render.py** – renders two opposite views (exact sphere clipped along the mouth curves) and composes
   `genus3_cusp_funnels.png`.

`python run_all.py` runs everything; `layout.pkl` is included so `python run_all.py --from 4` re-renders quickly.
Requirements: numpy, scipy, pyvista (vtk), matplotlib, pillow.
Only combinatorics and topology are exact; the Euclidean shape is illustrative, not an isometric embedding.

**Reproducibility.** `layout.pkl` is the exact stage-3 layout used for the figure; `run_all.py --from 4`
reproduces the figure from it. Re-running stage 3 converges to an equivalent layout (same topology checks,
no flips), but not bit-identically, because floating-point summation order (BLAS threading) accumulates over
200k L-BFGS iterations; the camera directions in `stage5_render.py` may then need adjusting.
