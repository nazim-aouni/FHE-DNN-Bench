#!/bin/bash
# One array task per compiler, each on its own whole node, running a sweep sequentially.
# Submit through submit.sh, which sets --array to the number of compilers.
#
# Inside a task, timed jobs still run one at a time (DESIGN A7): concurrent FHE jobs on
# one node compete for memory bandwidth and distort each other's latency. Parallelism
# comes from running the compilers on separate nodes at the same time.
#SBATCH --job-name=fhe-sweep
#SBATCH --partition=compute
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=128
#SBATCH --exclusive
#SBATCH --mem=0
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x-%A_%a.out
set -euo pipefail
source "$REPO/scripts/hpc/jubail/env.sh"

read -r -a names <<<"$COMPILERS"
compiler=${names[$SLURM_ARRAY_TASK_ID]}
echo "task $SLURM_ARRAY_TASK_ID: $compiler on $(hostname), $(nproc) CPUs, sweep $(basename "$SWEEP")"

# Records already written are skipped, so a task that hit its time limit can be resubmitted.
in_image "$compiler" python scripts/run_all.py \
    --sweep "${SWEEP/#$REPO//bench}" \
    --compiler "$compiler" \
    --local --no-aggregate \
    --out "${OUT/#$REPO//bench}"
