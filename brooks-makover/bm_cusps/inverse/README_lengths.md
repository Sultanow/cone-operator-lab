# Multi-length decoder pilot (additive v0.2 patch)

Apply the ZIP at the `brooks-makover/` level on top of v0.1. No core FEM files are changed. Keep the existing `inverse/cluster_results` directory (twelve production spectra). The new scripts rely on NumPy and the existing relative decoder.

## Reproduce the exploratory result

From `bm_cusps`:

```bash
python inverse/test_lengths.py
python inverse/decode_lengths.py inverse/cluster_results/n7_s12_h0.06_d7.0_N2000.json inverse/cluster_results/n7_s5946_h0.06_d7.0_N2000.json --reference-counts 0 0 0 5 1 --rmax 25
python inverse/evaluate_lengths.py --reference-counts 0 0 0 5 1
```

The filter bank contains 60 filters with support bound up to 4.1, below trace 8. It accounts for every repetition within the support, including the trace-3 repeat coinciding with trace 7. Reference multiplicities come from an independent W=8 graph enumeration. The target count is not supplied. The chosen bank is exploratory (selected after inspecting several trial settings), not an independently validated predictor. The estimate is approximately (1.97136, 0.07213, 2.82065, 1.15795, 5.93691); trace 7 fails. Alternative widths and cutoffs are intentionally retained. The relative trace identity remains conditional on the locality argument in the manuscript. No certified errors or unique graph reconstruction are claimed.

## Next Slurm jobs

The existing `relative.sbatch` accepts a parameter-file argument. Start two jobs, inspect runtime/memory, and then launch the second pair:

```bash
mkdir -p logs
sed -i 's/\r$//' inverse/slurm/lengths.tsv
sbatch --array=1-2%2 inverse/slurm/relative.sbatch inverse/slurm/lengths.tsv
# After successful completion, inspect sacct before submitting:
sbatch --array=3-4%2 inverse/slurm/relative.sbatch inverse/slurm/lengths.tsv
python inverse/evaluate_lengths.py --reference-counts 0 0 0 5 1 --rmax 25
```

The new pairs have depth parameter 7.0, h=0.04 (4,000 modes) and h=0.03 (5,000 modes). The existing 48 GB / 12 hour resource request is a starting point only. Large ARPACK eigenvector arrays and factorization can be expensive. The evaluation uses matched pairs, common cutoffs, three filter widths, and unconstrained h^2 extrapolation when enough meshes exist. Do not mix the shallower depth-5.5 spectra into the five-length inversion. Do not round a failed or unstable fit into a success. New cluster jobs have not been executed here.
