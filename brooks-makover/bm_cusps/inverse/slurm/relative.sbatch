#!/bin/bash
#SBATCH --job-name=bm-rscd
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=12:00:00
#SBATCH --output=logs/rscd_%A_%a.out
#SBATCH --error=logs/rscd_%A_%a.err
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
module load python/3.11 2>/dev/null || true
if [ -d .venv ]; then source .venv/bin/activate; fi
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export OPENBLAS_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK"
params=${1:-inverse/slurm/pilot.tsv}
line=$(sed -n "${SLURM_ARRAY_TASK_ID}p" "$params")
read -r n seed h depth neig <<< "$line"
[[ -n ${neig:-} ]] || { echo "Missing parameter row" >&2; exit 2; }
mkdir -p inverse/cluster_results
out="inverse/cluster_results/n${n}_s${seed}_h${h}_d${depth}_N${neig}.json"
python inverse/dirichlet_spectrum.py --n "$n" --seed "$seed" --h "$h" --T-ext "$depth" --neig "$neig" --out "$out"
