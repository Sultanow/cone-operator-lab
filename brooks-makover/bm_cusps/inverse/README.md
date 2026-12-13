# Relative Selberg Cycle Decoding (RSCD), pilot v0.1

Additive research module for `bm_cusps` v0.4.5. No changes to the existing FEM or graph modules. The aim is to recover the number of primitive **unoriented hyperbolic mixed-turn two-edge cycles**, not their labels, from paired Dirichlet spectra. For the loop-free examples this equals the multiplicity of the shortest arithmetic length, `2 acosh(3/2)`.

## Reproduce the completed numerical pilot

Run from the `bm_cusps` directory:

```bash
python inverse/test_decoder.py
python inverse/relative_decoder.py inverse/results/target_h008.json inverse/results/reference_h008.json --reference-count 0
python inverse/evaluate_campaign.py --directory inverse/results --out inverse/results/pilot_summary.csv
```

The raw spectra in `results/` are actual FEM calculations, not synthetic data. They are exploratory fallback-mesh results. The production `triangle` dependency was unavailable locally. The fallback uses SciPy/Shapely, with polygon-area and orientation checks; it is not a certified mesher. Dense generalized LAPACK (`gvx`) was used for seeds 12 and 5946 at h=.12 and .10; ARPACK shift-invert for h=.08 and control seeds 457, 10504. `ground_truth.json` contains the separate forward graph enumeration for evaluation only; the decoder does not read it. The original source SHA-256 values are recorded in every spectrum JSON. The new spectrum producer adds library versions and solver metadata to future runs. The maximum residual in the JSON is a discrete algebraic residual, not an eigenvalue or geometric error bound.

| seed | h | requested eigenvalues per surface | raw estimate | fixed r_max=12 | known count |
|---|---:|---:|---:|---:|---:|
| 12 | .12 | 500 | 2.322179 | 2.328267 | 2 |
| 12 | .10 | 700 | 2.231987 | 2.234021 | 2 |
| 12 | .08 | 700 | 2.188340 | 2.186988 | 2 |
| 457 | .12 | 500 | 1.160723 | 1.165420 | 1 |
| 10504 | .12 | 500 | .003302 | .002744 | 0 |

All rows use seed 5946 as reference (known count 0). All four graphs have n=7, cusp widths 4,14,24, genus 3, area 14 pi. Reference selection uses only the target's matching metadata and the reference graph's known count; this is **relative**, not inference from the original target's discrete L2 eigenvalues alone. No target labels or target graph enters the trace evaluation. The default filter was fixed before these pilot calculations. Sensitivity to alternative admissible filters is reported in `results/filter_sensitivity.csv`; one coarse p=6 result rounds to 3, a reason to require refinement rather than claim certified classification.

## Cluster campaign (not yet run)

Use the existing project environment, including `triangle`, NumPy and SciPy. The production command does not allow implicit fallback. Local fallback reproduction additionally requires Shapely >= 2.1 / GEOS >= 3.10.

```bash
cd /path/to/brooks-makover/bm_cusps
mkdir -p logs
# Start with the four 1000-mode jobs:
sbatch --array=1-4%4 inverse/slurm/relative.sbatch
# Then refine and vary cusp depth:
sbatch --array=5-12%4 inverse/slurm/relative.sbatch
# Once those jobs have completed:
python inverse/evaluate_campaign.py --rmax 12
```

The array uses a single-process ARPACK generalized shift-invert solve, not MPI/SLEPc; adapt partition, account, CPUs, RAM and time to the cluster. The 48 GB and 12 h requests are starting allocations, not measured requirements. The h=.04 jobs may be expensive; monitor the first tier before submission. Each output is atomically written and records the parameters, residual, and source hashes. The campaign evaluator matches spectra by geometry, mesh and source metadata and reports the common spectral cutoff, the raw count, and a fixed-cutoff comparison. Always inspect convergence in cutoff, mesh, cusp depth, and filter parameters; do not infer a rigorous integer from rounding alone. For broader studies, stratify by n and cusp widths, choose matched reference graphs with `reference_bank.py`, and hold out independent targets.

## Mathematical derivation

Write ell_m=2 acosh(m/2), m>=3, for the arithmetic length grid. A mixed positive L/R word of length q has trace at least q+1, so trace 3 isolates mixed words LR/RL of length two. Count each unoriented primitive geodesic once. For loop-free graphs this is exactly the number of hyperbolic two-edge cycles (parabolic double edges are not counted).

Let S,R be complete finite-area torsion-free hyperbolic surfaces with the same area and pairwise isometric standard cusps. Cut both at matching horocycles with an isometric collar extending inward by more than 2T; impose Dirichlet conditions. Let g be even with support in [-T,T] and h(r)=integral g(u) exp(i r u) du. The shifted wave equation for Delta-1/4 still has finite propagation speed one. At points farther than T from the cuts, the smoothed diagonal wave kernel agrees with that of the complete surface. At points within T of the cuts, all radius-T neighborhoods lie in the matched collars; differences between complete and Dirichlet diagonals cancel pairwise. The infinite tails also cancel in the difference of the truncated complete traces. Applying the finite-area Selberg trace formula to the resulting difference cancels the identity and universal parabolic terms, leaving the difference of the hyperbolic sums. The scattering information has not disappeared from the spectral theory; it is represented implicitly by the paired deep Dirichlet spectra. This locality argument is a proposed derivation to be reviewed mathematically, not a claim that the specific relative formula is a newly published theorem. It works first for smooth compactly supported time tests and extends to the piecewise-polynomial filter used here by smoothing and convergence of the traces (h=O(|r|^{-5}) or faster). The conservative collar condition is checked in the code.

Choose T=a+b between ell_3 and ell_4, and g=1_{[-a,a]} convolved with p normalized uniform boxes on [-b/p,b/p]. Then h(r)=2a sinc(ar) sinc(br/p)^p, sinc(x)=sin(x)/x. The support excludes every other primitive length and every repetition. The exact full-spectrum identity, with unoriented primitive geodesics, is

    sum_j h(sqrt(lambda_S,j-1/4)) - sum_j h(sqrt(lambda_R,j-1/4))
      = (C2hyp(S)-C2hyp(R)) ell_3 g(ell_3)/sinh(ell_3/2).

Imaginary spectral parameters for lambda<1/4 are included by analytic continuation. For a=1.8,b=.75,p=4 the denominator is .4972325992250564. The predicted trace difference for the example is .9944651984501128. The implementation uses a common finite spectral cutoff rather than merely the same number of modes. It does not certify completeness at that endpoint or the omitted tails. The fixed r_max comparison stays inside all computed pilot lists.

Sources: Werner Mueller, *Weyl's law in the theory of automorphic forms* (2007), finite-area trace formula; David Borthwick, *Spectral Theory: Basic Concepts and Applications*, GTM 284 (2020), Sec. 9.6.1, Thm. 9.38 (Dirichlet finite propagation). The combination with the arithmetic cycle-isolation filter is our proposed research direction; literature novelty not established.

## Paper

`paper/relative_decoder_section.tex` is a standalone section fragment for the current English manuscript, with the pilot results and limitations. Add the Borthwick entry from `paper/bibliography_additions.bib` and copy the figure into `figures/` if using the figure. Revise any existing abstract/conclusion claim that inverse reconstruction has not yet been attempted. Do not silently replace the older compact-surface/DtN results: these new Dirichlet spectra solve a different spectral problem.
