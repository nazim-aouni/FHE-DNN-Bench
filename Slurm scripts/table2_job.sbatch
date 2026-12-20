#!/bin/bash
# One (compiler, Table 2 row) job of a sweep: COMPILER, SWEEP and INDEX (position in
# `python scripts/run_all.py --sweep $SWEEP --dry-run`) come from the submitting script
# (submit_table2_small.sh or large_job_package.sbatch), with --mem and the placement.
# Whole node, one thread, protocol of docs/RUNNING.md section 5, no time limit but the
# partition's. The record goes to $OUT/<compiler>/ and results.jsonl as soon as it ends.
#SBATCH --job-name=t2x
#SBATCH --partition=compute
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=128
#SBATCH --exclusive
#SBATCH --time=7-00:00:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
: "${REPO:=$SLURM_SUBMIT_DIR}"
: "${SWEEP:?SWEEP is not set}"
: "${INDEX:?INDEX is not set}"
: "${OUT:=$REPO/results/raw}"
cd "$REPO"
export TMPDIR="$SCRATCH/tmp" XDG_CACHE_HOME="$SCRATCH/.cache" PYTHONUNBUFFERED=1
export FHE_BENCH_DATASETS=${FHE_BENCH_DATASETS:-$REPO/data/datasets}
mkdir -p "$TMPDIR" "$OUT"
# shellcheck disable=SC1091
source "Slurm scripts/compiler_env.sh"
run_id=$(python scripts/run_all.py --sweep "$SWEEP" --index "$INDEX" --dry-run | tail -1)
echo "$run_id on $(hostname): $(nproc) CPUs, $(free -g | awk '/Mem:/ {print $2}') GB RAM, $(date -Is)"
python scripts/run_all.py --sweep "$SWEEP" --index "$INDEX" --local --no-aggregate \
    --out "$OUT" ${FORCE:+--force}
echo "done $(date -Is)"
