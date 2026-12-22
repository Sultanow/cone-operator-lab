# Limits of spectral reconstruction and dual Selberg filters (Secs. 6.4-6.5)

Run everything from `bm_cusps/`. Requirements: numpy, scipy, networkx (optional), triangle (only via `chirp_model.tau_of_seed`).

| Script | What it does | Runtime |
|---|---|---|
| `ribbon.py` | Exact, trace-bounded enumeration of primitive closed geodesics (`trace_multiplicities`), cusp widths, word spectra, ribbon-graph isomorphism and canonical form, permutation-voltage covers. Self-check against the table of Sec. 6.2. | < 1 s |
| `gassmann_pair.py` | Sunada pair from GL(3,2) on Fano points/lines. Over an n = 2 base it finds two n = 14 BM graphs that are not isomorphic (also not as mirror images or plain multigraphs) but have equal cusp widths and trace multiplicities up to 60. Writes `gassmann_pair.json`. | ~10 s |
| `ambiguity_study.py N M` | N random connected n = 7 pairings. For each trace cutoff it counts non-isomorphic pairs with equal (cusp widths, c_3..c_M) and estimates how many other graphs share the data. `ambiguity_n7.json` holds the 40,000-sample run. | ~10 min |
| `chirp_model.py` | Model for the common P1 shift lambda_h = lambda (1 + C lambda h^2): the decoder bias is sum_m Dc_m [K_m(g~) - K_m(g)]. Reproduces the observed trace-3 bias at h = 0.08/0.06/0.04 with C = 0.119. | ~2 min |
| `dual_filters.py` | Library: even B-spline basis in [-T, T], length lattice ell(m) = 2 arcosh(m/2) with iterates, response matrix K_m. | - |
| `requirements.py` | Designs a dual filter per trace that minimises the predicted error: common shift, non-common part, and cut-off modelled with the observed N_S - N_R. Tabulates the single-mesh P1 resolution needed for rms <= 0.15. Writes `requirements.json`. | ~3 min |
| `real_test.py` | Dual filters on the h = 0.06 deep pair (seed 12 vs reference 5946), raw and dispersion-corrected. | ~30 s |
| `real_test_meshes.py` | Same filters on h = 0.06/0.04/0.03, plus h^2 fit and Richardson extrapolation. Writes `real_test_meshes.json`. | ~30 s |

Results (see the manuscript for context):

- Trace 3: corrected estimate 1.995 on every mesh.
- Traces 3-6: round correctly after extrapolation.
- Trace 7: not recovered by the a-priori dual filters (predicted single-mesh rms 14); the extrapolated filter bank of Sec. 6.3 does better.

The error model is an a-priori estimate, not a bound:

- the non-common error fraction (0.2) is assumed;
- the cut-off model uses one measured pair.

The decoders use only the reference graph's counts; target counts are printed only for evaluation.

## Certified spectra (not yet run)

`../slepc_spectrum.py` uses the same matrices as `dirichlet_spectrum.py`. It runs Krylov-Schur spectrum slicing with MUMPS and certifies completeness by Sylvester inertia. `--audit` checks existing ARPACK spectra for missing eigenvalues, using inertia counts only. `--selftest` compares against scipy on a small mesh.

Slurm files in `../slurm/`:

- `setup_slepc_env.sh`: one-time conda environment.
- `arpack_audit.sbatch`: audit of all files in `cluster_results/`, minutes.
- `slepc_calibration.sbatch`: seeds 12 and 5946 at h = 0.03 and 0.02, T_ext = 7, lambda <= 1600.

## Gaussian echoes and graph search (Sec. 6.8)

`gaussian_echo.py` (about 4 minutes) reads the trace multiplicities off the certified spectra with a Gaussian window instead of dual filters. It then enumerates all 44,105 connected cubic ribbon graphs with 14 vertices and cusp widths (24, 14, 4) and removes those that disagree. Only seed 12 and its mirror image remain. Without any spectrum it also shows that the exact multiplicities up to trace 61 determine each of these graphs up to mirror image (`last_pair.json` holds the only two graphs, with their mirror images, that agree up to trace 60). The folder `gaussian_echo/` holds the echogram, the sensitivity to blur, mesh and cutoff, the controls (seeds 457, 10504), the graphs left after each trace, the share of graphs determined by their multiplicities, the weights compared with the dual filters, and a check of the graph count by random sampling.
