#!/bin/bash
# Train one Table 2 network on one GPU (array task = index in
# `python scripts/train_table2.py --list`). Submitted by submit_train_table2.sh, which
# sets the partition, account and GPU request; not meant to be run directly.
#SBATCH --job-name=t2-train
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=2-00:00:00
#SBATCH --output=logs/%x-%A_%a.out
set -euo pipefail

: "${REPO:=$SLURM_SUBMIT_DIR}"
: "${TRAIN_VENV:=$SCRATCH/envs/fhe-train-gpu}"
cd "$REPO"
export TMPDIR="$SCRATCH/tmp" XDG_CACHE_HOME="$SCRATCH/.cache" PYTHONUNBUFFERED=1
export FHE_BENCH_DATASETS=${FHE_BENCH_DATASETS:-$REPO/data/datasets}
export TQDM_MININTERVAL=60   # one progress line a minute in the log, not thousands
mkdir -p "$TMPDIR"
[[ -n ${TORCH_MODULE:-} ]] && module load "$TORCH_MODULE"
source "$TRAIN_VENV/bin/activate"

echo "task $SLURM_ARRAY_TASK_ID on $(hostname), $(date -Is)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
# --force is not passed: a network already trained is kept (resubmitting resumes).
python scripts/train_table2.py --index "$SLURM_ARRAY_TASK_ID" --device cuda \
    --workers $((SLURM_CPUS_PER_TASK - 2)) ${FORCE:+--force}
echo "task $SLURM_ARRAY_TASK_ID done $(date -Is)"
