#!/bin/bash
# Submit the Orion-paper evaluation on Jubail, then aggregation once every task ends.
#
#   bash "Slurm scripts/submit_orion_paper.sh"
#   PARALLEL=5 bash "Slurm scripts/submit_orion_paper.sh"       # fewer nodes at once
#   INDICES=0,1 bash "Slurm scripts/submit_orion_paper.sh"      # rerun chosen tasks only
#   CONSTRAINT=<feature> INDICES=0 bash "Slurm scripts/submit_orion_paper.sh"
#       e.g. ResNet-18 on a 1 TB Bergamo node if it ran out of memory on a 480 GB node
#       (list the node features with: sinfo -o "%20N %f")
set -euo pipefail
cd "$(dirname "$0")/.."
export REPO=$PWD
export SWEEP=${SWEEP:-$REPO/configs/sweeps/orion-paper.yaml}
source scripts/hpc/jubail/env.sh
mkdir -p logs

# Number of configurations, read from the sweep inside the Orion image.
count=$(in_image orion python scripts/run_all.py --sweep "${SWEEP/#$REPO//bench}" --count)
array=${INDICES:-0-$((count - 1))}%${PARALLEL:-10}
extra=()
[[ -n ${CONSTRAINT:-} ]] && extra+=(--constraint="$CONSTRAINT")

sweep_id=$(sbatch --parsable --export=ALL --array="$array" "${extra[@]}" \
    "Slurm scripts/orion_paper.sbatch")
agg_id=$(sbatch --parsable --export=ALL --dependency="afterany:$sweep_id" \
    scripts/hpc/jubail/aggregate.sbatch)
echo "orion-paper: $count configurations, array $sweep_id ($array), aggregate $agg_id"
echo "watch:   squeue -u ${USER:-$(whoami)}"
echo "results: tail -f $OUT/orion/results.jsonl      logs: $REPO/logs/"
