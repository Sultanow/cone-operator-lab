#!/bin/bash
# SLEPc calibration run: certified-complete spectra for the reference pair, two finer meshes.
#   sbatch --array=1-4 inverse/slurm/slepc_calibration.sbatch      (run from bm_cusps/)
# Task 1/2: seed 12 / 5946 at h = 0.03; task 3/4: seed 12 / 5946 at h = 0.02.  T_ext = 7, lambda <= 1600 (r <= 40).
#SBATCH --job-name=bm-slepc
#SBATCH --partition=std
#SBATCH --nodes=1
#SBATCH --ntasks=32
#SBATCH --cpus-per-task=1
#SBATCH --mem=160G
#SBATCH --time=12:00:00
#SBATCH --output=/home/esul01/data/outputs/logs/bm-slepc-%A_%a.out
set -euo pipefail
source /home/jupyter/anaconda3/etc/profile.d/conda.sh
conda activate /home/esul01/envs/slepc
export OMP_NUM_THREADS=1
case "${SLURM_ARRAY_TASK_ID}" in
  1) SEED=12;   H=0.03 ;;
  2) SEED=5946; H=0.03 ;;
  3) SEED=12;   H=0.02 ;;
  4) SEED=5946; H=0.02 ;;
esac
LAMMAX=1600.0
OUTDIR=inverse/cluster_results_slepc
mkdir -p "$OUTDIR"
MUMPS_OPTS="-mat_mumps_icntl_13 1 -mat_mumps_icntl_24 1"
# 0) self-test against scipy eigsh (small mesh), stops the job if it fails
srun -n 4 python inverse/slepc_spectrum.py --selftest $MUMPS_OPTS
# 1) certified spectrum by spectrum slicing (16 slices x 2 ranks)
srun -n 32 python inverse/slepc_spectrum.py --seed $SEED --h $H --T-ext 7 --lam-max $LAMMAX --partitions 16 \
     --out "$OUTDIR/n7_s${SEED}_h${H}_d7.0_slepc.json" $MUMPS_OPTS -eps_krylovschur_nev 300 -log_view :"$OUTDIR/n7_s${SEED}_h${H}.logview"
