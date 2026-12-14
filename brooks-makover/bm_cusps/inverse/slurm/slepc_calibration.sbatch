#!/bin/bash
# SLEPc calibration run: certified-complete spectra for the reference pair, two finer meshes.
#   sbatch --array=1-8 inverse/slurm/slepc_calibration.sbatch      (run from bm_cusps/)
# Tasks 1-4: P1 (production mesh), seed 12 / 5946 at h = 0.03 and 0.02.
# Tasks 5-8: P2 (fixed domain, p2/bmp2.py), seed 12 / 5946 at h = 0.06 and 0.04.  T_ext = 7, lambda <= 1600 (r <= 40).
# Tasks 9-12: depth test, P2 h = 0.04 at T_ext = 5.5 and 8.5 (seed 12 / 5946): is the trace-7 offset a truncation effect?
#   sbatch --array=9-12 inverse/slurm/slepc_calibration.sbatch
#SBATCH --job-name=bm-slepc
#SBATCH --partition=std
#SBATCH --nodes=1
#SBATCH --ntasks=32
#SBATCH --cpus-per-task=1
#SBATCH --mem=160G
#SBATCH --time=02:00:00
#SBATCH --output=/home/esul01/data/outputs/logs/bm-slepc-%A_%a.out
set -euo pipefail
source /home/jupyter/anaconda3/etc/profile.d/conda.sh
conda activate /home/esul01/envs/slepc
export OMP_NUM_THREADS=1
# conda Open MPI: UCX hangs on this cluster (netlink); single-node jobs use shared memory / TCP instead
export OMPI_MCA_pml=^ucx OMPI_MCA_osc=^ucx OMPI_MCA_btl=^uct
case "${SLURM_ARRAY_TASK_ID}" in
  1) SEED=12;   H=0.03; EL=P1 ;;
  2) SEED=5946; H=0.03; EL=P1 ;;
  3) SEED=12;   H=0.02; EL=P1 ;;
  4) SEED=5946; H=0.02; EL=P1 ;;
  5) SEED=12;   H=0.06; EL=P2 ;;
  6) SEED=5946; H=0.06; EL=P2 ;;
  7) SEED=12;   H=0.04; EL=P2 ;;
  8) SEED=5946; H=0.04; EL=P2 ;;
  9) SEED=12;   H=0.04; EL=P2; TEXT=5.5 ;;
 10) SEED=5946; H=0.04; EL=P2; TEXT=5.5 ;;
 11) SEED=12;   H=0.04; EL=P2; TEXT=8.5 ;;
 12) SEED=5946; H=0.04; EL=P2; TEXT=8.5 ;;
esac
TEXT=${TEXT:-7.0}
LAMMAX=1600.0
OUTDIR=inverse/cluster_results_slepc
mkdir -p "$OUTDIR"
MUMPS_OPTS=""   # the script sets -eps_krylovschur_detect_zeros and -mat_mumps_icntl_13/24, -mat_mumps_cntl_3 itself
# 0) self-test against scipy eigsh (small mesh), stops the job if it fails
mpiexec -n 4 python inverse/slepc_spectrum.py --selftest $MUMPS_OPTS
# 1) certified spectrum by spectrum slicing (32 slices x 1 rank: sequential MUMPS per slice, exact inertia)
mpiexec -n 32 python inverse/slepc_spectrum.py --element $EL --seed $SEED --h $H --T-ext $TEXT --lam-max $LAMMAX --partitions 32 \
     --out "$OUTDIR/n7_s${SEED}_${EL}_h${H}_d${TEXT}_slepc.json" $MUMPS_OPTS -eps_krylovschur_nev 300 -log_view :"$OUTDIR/n7_s${SEED}_${EL}_h${H}_d${TEXT}.logview"
