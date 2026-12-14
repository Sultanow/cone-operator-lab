#!/bin/bash
# Inertia audit of the existing ARPACK spectra (no eigenvectors, minutes): are eigenvalues missing?
#   sbatch inverse/slurm/arpack_audit.sbatch      (run from bm_cusps/)
#SBATCH --job-name=bm-audit
#SBATCH --partition=std
#SBATCH --nodes=1
#SBATCH --ntasks=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=/home/esul01/data/outputs/logs/bm-audit-%j.out
set -euo pipefail
source /home/jupyter/anaconda3/etc/profile.d/conda.sh
conda activate /home/esul01/envs/slepc
export OMP_NUM_THREADS=1
mkdir -p inverse/audit
for f in inverse/cluster_results/n7_s*_h*_d*_N*.json; do
  b=$(basename "$f" .json)
  read SEED H TEXT < <(python -c "import json,sys; d=json.load(open('$f')); print(d['seed'], d['h'], d['T_ext'])")
  srun -n 4 python inverse/slepc_spectrum.py --audit "$f" --seed $SEED --h $H --T-ext $TEXT --audit-points 20 \
       --out "inverse/audit/${b}_audit.json" -mat_mumps_icntl_13 1 -mat_mumps_icntl_24 1
done
