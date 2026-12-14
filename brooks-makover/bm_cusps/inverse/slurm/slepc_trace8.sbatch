#!/bin/bash
# Trace-8 run: certified-complete P2 spectra of the reference pair up to lambda = 2550 (r <= 50.5),
# two meshes for Richardson in h^4 (h = 0.025 and 0.03), T_ext = 7.
#   sbatch --array=1-4 inverse/slurm/slepc_trace8.sbatch      (run from bm_cusps/)
# Sizes (measured with p2/bmp2.py): h = 0.025 -> 331k unknowns, h = 0.03 -> 235k; ~9k eigenpairs each.
# 64 ranks = 64 slicing partitions of one rank each (sequential MUMPS per slice, exact inertia);
# ~3 GB per rank, so two tasks fit on n12/n13 (768 GB) and one on n11 (384 GB): all four run at once.
# Expected wall time 30-60 min per task (from the h = 0.04 runs: 139k unknowns, 5.7k pairs, ~10 min on 32 ranks).
#SBATCH --job-name=bm-trace8
#SBATCH --partition=std
#SBATCH --nodes=1
#SBATCH --ntasks=64
#SBATCH --cpus-per-task=1
#SBATCH --mem=300G
#SBATCH --time=06:00:00
#SBATCH --output=/home/esul01/data/outputs/logs/bm-trace8-%A_%a.out
set -euo pipefail
source /home/jupyter/anaconda3/etc/profile.d/conda.sh
conda activate /home/esul01/envs/slepc
export OMP_NUM_THREADS=1
# conda Open MPI: UCX hangs on this cluster (netlink); single-node jobs use shared memory / TCP instead
export OMPI_MCA_pml=^ucx OMPI_MCA_osc=^ucx OMPI_MCA_btl=^uct
case "${SLURM_ARRAY_TASK_ID}" in
  1) SEED=12;   H=0.025 ;;
  2) SEED=5946; H=0.025 ;;
  3) SEED=12;   H=0.03  ;;
  4) SEED=5946; H=0.03  ;;
esac
EL=P2
TEXT=7.0
LAMMAX=2550.0
NP=${SLURM_NTASKS:-64}
OUTDIR=inverse/cluster_results_slepc
mkdir -p "$OUTDIR"
TAG="n7_s${SEED}_${EL}_h${H}_d${TEXT}_L2550"
# 0) self-test against scipy eigsh (small mesh), stops the job if it fails
mpiexec -n 4 python inverse/slepc_spectrum.py --selftest
# 1) certified spectrum by spectrum slicing (NP slices x 1 rank); the script sets
#    -eps_krylovschur_detect_zeros and the MUMPS options itself; ~140 eigenvalues per slice, so nev 150
mpiexec -n $NP python inverse/slepc_spectrum.py --element $EL --seed $SEED --h $H --T-ext $TEXT --lam-max $LAMMAX \
     --partitions $NP --out "$OUTDIR/${TAG}_slepc.json" -eps_krylovschur_nev 150 -log_view :"$OUTDIR/${TAG}.logview"
