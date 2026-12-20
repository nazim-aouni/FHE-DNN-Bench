#!/bin/bash
# Smoke test of the large job package: the same row jobs as large_job_package.sbatch
# (same row scripts, same sweeps), but each one
#   - on the c2 reservation (dn nodes, 28 cores, ~102 GB each), not on whole compute nodes;
#   - with --mem=$SMOKE_MEM (default 16G) and $SMOKE_CPUS cores (default 4), sharing nodes
#     with this user's other smoke jobs (--exclusive=user);
#   - with a short time limit ($SMOKE_TIME, default 1 day);
#   - writing its records to results/smoke/, never to
#     results/raw/, so a smoke OOM record never makes the real package
#     skip a row.
# Its only purpose is to check that every (compiler, row) starts, compiles and begins to
# run without error; most rows are expected to run out of memory at 16G later.
#
#   bash "Slurm scripts/smoke_large_jobs.sh"     # SCRATCH must be set (normally /scratch/<user>)
#   COMPILERS="ant_ace fhelipe" bash "Slurm scripts/smoke_large_jobs.sh"
#
# Env: COMPILERS (default "orion orbit ant_ace fhelipe"), SMOKE_MEM, SMOKE_CPUS,
#      SMOKE_TIME, SMOKE_OPTS (extra sbatch options), ONLY (a row id; only that row).
set -euo pipefail
cd "$(dirname "$0")/.."
REPO=$PWD
: "${COMPILERS:=orion orbit ant_ace fhelipe}"
: "${SMOKE_MEM:=16G}" "${SMOKE_CPUS:=4}" "${SMOKE_TIME:=1-00:00:00}" "${ONLY:=}"
# SMOKE_RES: reservation (default c2); SMOKE_RES= (empty) submits to the compute partition.
: "${SMOKE_RES=c2}"
OUT=$REPO/results/smoke
mkdir -p "$OUT" logs/smoke
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1   # login-node process cap
PY=$SCRATCH/envs/fhe-orion/bin/python
read -r -a extra <<< "${SMOKE_OPTS:-}"
want() { [[ " $COMPILERS " == *" $1 "* ]]; }
common=(--parsable ${SMOKE_RES:+--reservation=$SMOKE_RES} --partition=compute --exclusive=user
        --cpus-per-task="$SMOKE_CPUS" --mem="$SMOKE_MEM" --time="$SMOKE_TIME" "${extra[@]}")
sub() {  # sub <name> <script> <exports>
    local id
    id=$(sbatch "${common[@]}" --job-name="$1" --output="logs/smoke/$1-%j.out" \
        --export="ALL,SCRATCH=$SCRATCH,$3" "$2")
    printf '%-10s %-48s job %s\n' "$(cut -d- -f2 <<< "$1")" "$1" "$id"
    echo "$id $1" >> logs/smoke/submitted.txt
}

if want orion; then
    i=0
    while read -r run_id; do
        bench=${run_id#orion__}; bench=${bench%%__*}
        case $bench in t2_mlp_mnist|t2_lola_mnist|t2_lenet5_mnist) i=$((i + 1)); continue ;; esac
        [[ -z $ONLY || $ONLY == "$bench" ]] &&
            sub "s-orion-$bench" "Slurm scripts/orion_table2.sbatch" \
                "SWEEP=$REPO/configs/sweeps/orion-table2.yaml,INDEX=$i,OUT=$OUT,FORCE=1,ORION_IO_MODE="
        i=$((i + 1))
    done < <("$PY" scripts/run_all.py --sweep configs/sweeps/orion-table2.yaml --dry-run 2>/dev/null)
fi
for comp in orbit ant_ace fhelipe; do
    want "$comp" || continue
    "$PY" scripts/list_jobs.py configs/sweeps/table2-others-large.yaml --record-unsupported "$OUT" |
    while IFS=$'\t' read -r idx _ c bench _; do
        [[ $c == "$comp" ]] || continue
        [[ -z $ONLY || $ONLY == "$bench" ]] || continue
        sub "s-$comp-$bench" "Slurm scripts/table2_job.sbatch" \
            "COMPILER=$comp,SWEEP=$REPO/configs/sweeps/table2-others-large.yaml,INDEX=$idx,OUT=$OUT,FORCE=1"
    done
done
