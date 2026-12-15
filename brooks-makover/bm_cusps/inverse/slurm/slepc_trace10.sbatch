#!/bin/bash
# Trace-10 run: certified-complete P2 spectra of the reference pair up to lambda = 10000.5 (r <= 100),
# two meshes for Richardson in h^4 (h = 0.02 and 0.015), T_ext = 7. The interval is cut into four lambda
# windows (one array task each), and each window into NS independent one-process slices. Every slice runs
# its own SLEPc spectrum slicing with a sequential MUMPS LDL^T and certifies itself by Sylvester inertia at
# both ends; inverse/merge_windows.py joins all slices and checks that neighbours computed the same inertia
# at their common end. Why slices instead of SLEPc's MPI partitions: in the first two pilots (jobs 178530,
# 178539; h = 0.015, window [7500, 10000.5]) one MUMPS factorisation crashed with SIGSEGV after ~15 min
# (unlimited stack, 64 and 60 partitions), and MPI_ABORT then killed all ranks. Here a crash costs one slice,
# which is retried with a different number of eigenvalues per shift (other shifts inside the slice).
#
#   task  1-4 : seed 12,   h = 0.015, windows 1-4      task  9-12: seed 12,   h = 0.02, windows 1-4
#   task  5-8 : seed 5946, h = 0.015, windows 1-4      task 13-16: seed 5946, h = 0.02, windows 1-4
#
#   sbatch --array=4 inverse/slurm/slepc_trace10.sbatch                  # pilot: costliest window
#   sbatch --array=1-8 --ntasks=48 --mem=370G inverse/slurm/slepc_trace10.sbatch   # h = 0.015: 21-36 min, <= 251 GB per task
#     (job 178655; 60 slices at a time hit the memory limit at 360 GB, retries recovered them. The first
#     h = 0.015 spectra, job 178619, were discarded: Triangle read the area bound '6.48e-05' as 6.48, see bmsurf.py)
#   sbatch --array=9-16 --mem=340G inverse/slurm/slepc_trace10.sbatch    # h = 0.02 (also fits n11)
#   python inverse/merge_windows.py                                      # afterwards, no cluster needed
#   ONLY="7 23" sbatch --array=4 ...    # rerun only the listed slices of a window (existing slices are kept)
#   SLICE_TIMEOUT=2h sbatch ...         # per attempt; default 75 min at h = 0.02 (a slice took 13-28 min), 3 h at 0.015
#   A slice that hangs is killed and retried with other shifts; in job 178553 one whole-window run
#   (h = 0.02, window 3) sat at about one busy core for 45 min after its siblings had finished in 28 min.
#SBATCH --job-name=bm-trace10
#SBATCH --partition=std
#SBATCH --nodes=1
#SBATCH --ntasks=60
#SBATCH --cpus-per-task=1
#SBATCH --mem=700G
#SBATCH --time=10:00:00
#SBATCH --output=/home/esul01/data/outputs/logs/bm-trace10-%A_%a.out
set -uo pipefail
source /home/jupyter/anaconda3/etc/profile.d/conda.sh
conda activate /home/esul01/envs/slepc
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
ulimit -s unlimited 2>/dev/null || ulimit -s "$(ulimit -H -s)"
# conda Open MPI: UCX hangs on this cluster (netlink); single-node jobs use shared memory / TCP instead
export OMPI_MCA_pml=^ucx OMPI_MCA_osc=^ucx OMPI_MCA_btl=^uct
T=${SLURM_ARRAY_TASK_ID}
SEEDS=(12 5946); EDGES=(-0.01 2500.0 5000.0 7500.0 10000.5)
if (( T <= 8 )); then H=0.015; else H=0.02; fi
I=$(( (T - 1) % 8 ))
SEED=${SEEDS[$(( I / 4 ))]}
WIN=$(( I % 4 + 1 ))
LO=${EDGES[$(( WIN - 1 ))]}; HI=${EDGES[$WIN]}
EL=P2; TEXT=7.0
if [[ -z "${SLICE_TIMEOUT:-}" ]]; then if [[ $H == 0.02 ]]; then SLICE_TIMEOUT=75m; else SLICE_TIMEOUT=3h; fi; fi
NP=${SLURM_NTASKS:-60}            # slices running at the same time
NS=${NS:-60}                      # slices per window (about 150 eigenvalues each)
OUTDIR=inverse/cluster_results_slepc/trace10_windows
mkdir -p "$OUTDIR"
TAG="n7_s${SEED}_${EL}_h${H}_d${TEXT}_L10000_w${WIN}"
MATS="${TMPDIR:-/tmp}/bm_${TAG}_${SLURM_JOB_ID}.npz"
echo "task $T: seed $SEED, h $H, window $WIN = [$LO, $HI], $NS slices, $NP at a time, timeout $SLICE_TIMEOUT, stack $(ulimit -s)"
COMMON=(--element $EL --seed $SEED --h $H --T-ext $TEXT)
# 0) self-test against scipy eigsh (small mesh); stops the job if it fails
mpiexec -n 4 python inverse/slepc_spectrum.py --selftest || exit 1
# 1) matrices once (all slices load them)
mpiexec -n 1 --bind-to none python inverse/slepc_spectrum.py "${COMMON[@]}" --save-matrices "$MATS" || exit 1
# 2) slices: independent single-process runs, up to three attempts each
run_slice() {
    local i=$1 a b out log nev
    read -r a b < <(awk -v lo="$LO" -v hi="$HI" -v ns="$NS" -v i="$i" \
        'BEGIN { printf "%.10g %.10g\n", (i == 0 ? lo : lo + (hi - lo) * i / ns), (i == ns - 1 ? hi : lo + (hi - lo) * (i + 1) / ns) }')
    out=$(printf "%s/%s_s%02d_slepc.json" "$OUTDIR" "$TAG" "$i")
    [[ -s "$out" ]] && { echo "slice $i: exists"; return 0; }
    log=$(printf "%s/%s_s%02d.log" "$OUTDIR" "$TAG" "$i")
    for nev in 150 110 190; do
        timeout "$SLICE_TIMEOUT" mpiexec -n 1 --bind-to none python inverse/slepc_spectrum.py "${COMMON[@]}" --matrices "$MATS" \
            --lam-lo "$a" --lam-max "$b" --partitions 1 --out "$out" -eps_krylovschur_nev $nev >> "$log" 2>&1
        rc=$?
        if (( rc == 0 )) && grep -q '"certified": true' "$out" 2>/dev/null; then
            echo "slice $i [$a, $b] nev $nev: $(grep -a 'done:' "$log" | tail -n 1)"; return 0
        fi
        echo "slice $i [$a, $b] nev $nev: FAILED (exit $rc) $(grep -a -m1 -E 'SEGV|ERROR|Error|certified=False' "$log")"
        rm -f "$out"
    done
    return 1
}
export -f run_slice; export LO HI NS OUTDIR TAG MATS EL SEED H TEXT SLICE_TIMEOUT
export COMMON_STR="${COMMON[*]}"
if [[ -n "${ONLY:-}" ]]; then LIST=$ONLY; else LIST=$(seq 0 $(( NS - 1 ))); fi
printf "%s\n" $LIST | xargs -P "$NP" -I{} bash -c 'COMMON=($COMMON_STR); run_slice {}'
rm -f "$MATS"
n_ok=$(ls "$OUTDIR"/${TAG}_s??_slepc.json 2>/dev/null | wc -l)
echo "window $WIN: $n_ok of $NS slices present"
(( n_ok == NS ))
