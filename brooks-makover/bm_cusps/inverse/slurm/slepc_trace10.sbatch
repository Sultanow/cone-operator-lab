#!/bin/bash
# Trace-10 run: certified-complete P2 spectra of the reference pair up to lambda = 10000.5 (r <= 100),
# two meshes for Richardson in h^4 (h = 0.02 and 0.015), T_ext = 7. The interval is cut into four
# lambda windows, each an independent task with its own Sylvester-inertia certificate at both ends;
# inverse/merge_windows.py joins them and checks that neighbouring windows agree at their common end.
#
#   task  1-4 : seed 12,   h = 0.015, windows 1-4      task  9-12: seed 12,   h = 0.02, windows 1-4
#   task  5-8 : seed 5946, h = 0.015, windows 1-4      task 13-16: seed 5946, h = 0.02, windows 1-4
#
#   sbatch --array=4 inverse/slurm/slepc_trace10.sbatch                  # pilot: costliest window
#   (first pilot, job 178530: SEGV in one rank after 17 min at 0.81M unknowns, 424 GB; hence the unlimited
#    stack for MUMPS's frontal matrices, a larger MUMPS workspace and 60 instead of 64 slices)
#   sbatch --array=1-3,5-8 inverse/slurm/slepc_trace10.sbatch            # h = 0.015 (one per 768-GB node)
#   sbatch --array=9-16 --mem=340G inverse/slurm/slepc_trace10.sbatch    # h = 0.02 (also fits n11)
#   python inverse/merge_windows.py                                      # afterwards, no cluster needed
#
# Sizes (scaled from the trace-8 run, 331k unknowns at h = 0.025, 64 ranks, 165 GB, 6 min):
# h = 0.015 -> ~0.92M unknowns, ~7 GB per rank; h = 0.02 -> ~0.52M, ~4 GB per rank; ~9k eigenpairs per window.
#SBATCH --job-name=bm-trace10
#SBATCH --partition=std
#SBATCH --nodes=1
#SBATCH --ntasks=60
#SBATCH --cpus-per-task=1
#SBATCH --mem=700G
#SBATCH --time=08:00:00
#SBATCH --output=/home/esul01/data/outputs/logs/bm-trace10-%A_%a.out
set -euo pipefail
source /home/jupyter/anaconda3/etc/profile.d/conda.sh
conda activate /home/esul01/envs/slepc
export OMP_NUM_THREADS=1
# MUMPS keeps frontal matrices partly on the stack; indefinite LDL^T at large shifts delays pivots and grows them
ulimit -s unlimited 2>/dev/null || ulimit -s "$(ulimit -H -s)"
echo "stack limit: $(ulimit -s)"
# conda Open MPI: UCX hangs on this cluster (netlink); single-node jobs use shared memory / TCP instead
export OMPI_MCA_pml=^ucx OMPI_MCA_osc=^ucx OMPI_MCA_btl=^uct
T=${SLURM_ARRAY_TASK_ID}
SEEDS=(12 5946); EDGES=(-0.01 2500.0 5000.0 7500.0 10000.5)
if (( T <= 8 )); then H=0.015; else H=0.02; fi
I=$(( (T - 1) % 8 ))
SEED=${SEEDS[$(( I / 4 ))]}
WIN=$(( I % 4 + 1 ))
LO=${EDGES[$(( WIN - 1 ))]}; HI=${EDGES[$WIN]}
EL=P2
TEXT=7.0
NP=${SLURM_NTASKS:-60}
OUTDIR=inverse/cluster_results_slepc/trace10_windows
mkdir -p "$OUTDIR"
TAG="n7_s${SEED}_${EL}_h${H}_d${TEXT}_L10000_w${WIN}"
echo "task $T: seed $SEED, h $H, window $WIN = [$LO, $HI], $NP ranks"
# 0) self-test against scipy eigsh (small mesh), stops the job if it fails
mpiexec -n 4 python inverse/slepc_spectrum.py --selftest
# 1) certified spectrum of the window by spectrum slicing (NP slices x 1 rank, ~140 eigenvalues each)
mpiexec -n $NP python inverse/slepc_spectrum.py --element $EL --seed $SEED --h $H --T-ext $TEXT \
     --lam-lo $LO --lam-max $HI --partitions $NP --out "$OUTDIR/${TAG}_slepc.json" \
     -eps_krylovschur_nev 150 -mat_mumps_icntl_14 60 -st_mat_mumps_icntl_14 60 -options_left -log_view :"$OUTDIR/${TAG}.logview"
