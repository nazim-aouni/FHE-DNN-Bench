#!/bin/bash
# Orion on the networks of its paper (ASPLOS 2025, Table 2) plus the smoke benchmarks.
#
# One array task = one configuration (benchmark x parameter profile) of
# configs/sweeps/orion-paper.yaml, on its own whole node, so up to 10 configurations
# run at the same time (Jubail runs at most 10 "medium" jobs per user at once).
# Submit with `bash "Slurm scripts/submit_orion_paper.sh"`, which sets --array from the
# sweep; the --array below matches the current sweep (30 configurations).
#
# Evaluation protocol (docs/RUNNING.md, section 5): 1 warm-up run, then at least 5 timed
# runs and more until they add up to 60 s, at most 30. No time limit per configuration:
# the only limit is the partition's maximum walltime (7 days), set below.
#
# The task runs alone on its node (--exclusive): concurrent FHE jobs on one node compete
# for memory bandwidth, and the bootstrapped networks need tens to hundreds of GB.
#SBATCH --job-name=orion-paper
#SBATCH --partition=compute
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=128
#SBATCH --exclusive
#SBATCH --mem=0
#SBATCH --time=7-00:00:00
#SBATCH --array=0-29%10
#SBATCH --output=logs/%x-%A_%a.out
set -euo pipefail

: "${REPO:=$SCRATCH/fhe-dnn-bench}"
: "${SWEEP:=$REPO/configs/sweeps/orion-paper.yaml}"
source "$REPO/scripts/hpc/jubail/env.sh"

echo "task $SLURM_ARRAY_TASK_ID of $(basename "$SWEEP") on $(hostname)," \
    "$(nproc) CPUs, $(free -g | awk '/Mem:/ {print $2}') GB RAM, $(date -Is)"

# Runs configuration number $SLURM_ARRAY_TASK_ID of the sweep. Its result goes to
# $OUT/orion/<run_id>.json and is appended to $OUT/orion/results.jsonl as soon as it
# ends. A configuration already recorded is skipped, so a resubmitted task resumes.
in_image orion python scripts/run_all.py \
    --sweep "${SWEEP/#$REPO//bench}" \
    --index "$SLURM_ARRAY_TASK_ID" \
    --local --no-aggregate \
    --out "${OUT/#$REPO//bench}"

echo "task $SLURM_ARRAY_TASK_ID done $(date -Is)"
