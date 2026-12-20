#!/bin/bash
# One row of Table 2 of the Orion paper (configs/sweeps/orion-table2.yaml), on its own
# whole node. Submitted by submit_orion_table2.sh, once per row, with that row's index
# (INDEX) and memory (--mem, from the sweep's slurm_mem); not meant to be run directly.
#
# Protocol (docs/RUNNING.md, section 5): 1 warm-up, then at least 5 timed runs and more
# until they add up to 60 s, at most 30; the ImageNet rows run a single inference, as
# in the paper. No time limit apart from the partition's 7 days.
#
# --exclusive: concurrent FHE jobs on one node compete for memory bandwidth.
# Orion runs from the Python environment made by setup_orion.sh (no container).
#SBATCH --job-name=orion-t2
#SBATCH --partition=compute
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=128
#SBATCH --exclusive
#SBATCH --time=7-00:00:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail

: "${REPO:=$SLURM_SUBMIT_DIR}"
: "${ORION_VENV:=$SCRATCH/envs/fhe-orion}"
: "${SWEEP:=$REPO/configs/sweeps/orion-table2.yaml}"
: "${OUT:=$REPO/results/raw}"
: "${INDEX:?INDEX (the row of the sweep) is not set}"
cd "$REPO"
export TMPDIR="$SCRATCH/tmp" XDG_CACHE_HOME="$SCRATCH/.cache" PYTHONUNBUFFERED=1
[[ -n ${ORION_IO_MODE:-} ]] || unset ORION_IO_MODE   # empty: the spec decides
export FHE_BENCH_DATASETS=${FHE_BENCH_DATASETS:-$REPO/data/datasets}
mkdir -p "$TMPDIR" "$OUT"
source "$ORION_VENV/bin/activate"

run_id=$(python scripts/run_all.py --sweep "$SWEEP" --index "$INDEX" --dry-run | tail -1)
bench=${run_id#orion__}; bench=${bench%%__*}
echo "row $INDEX: $bench on $(hostname), $(nproc) CPUs," \
    "$(free -g | awk '/Mem:/ {print $2}') GB RAM, $(date -Is)"
python -c "import orion" || { echo "orion is not importable from $ORION_VENV" >&2; exit 1; }

# The result goes to $OUT/orion/<run_id>.json and is appended to
# $OUT/orion/results.jsonl as soon as the row ends. A row already recorded is skipped,
# so resubmitting resumes.
# FORCE=1 reruns a recorded row (e.g. after an OOM); ORION_IO_MODE=save (exported by
# the submit script) puts that row's keys and diagonals on disk.
python scripts/run_all.py --sweep "$SWEEP" --index "$INDEX" --local --no-aggregate \
    --out "$OUT" ${FORCE:+--force}

# Rows run with keys and weights on disk (ImageNet) leave HDF5 files of hundreds of GB.
find "$REPO/results/work/orion/$bench" -name '*.h5' -delete 2>/dev/null || true
echo "row $INDEX done $(date -Is)"
