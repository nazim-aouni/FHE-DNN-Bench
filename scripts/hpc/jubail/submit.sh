#!/bin/bash
# Submit a sweep on Jubail: one whole node per compiler, then aggregation.
#
#   bash scripts/hpc/jubail/submit.sh                       # full sweep, all compilers
#   SWEEP=$PWD/configs/sweeps/smoke.yaml bash scripts/hpc/jubail/submit.sh
#   COMPILERS="heir eva" bash scripts/hpc/jubail/submit.sh  # a subset
#   PARTITION=preempt TIME=02:00:00 bash scripts/hpc/jubail/submit.sh   # quick test
set -euo pipefail
cd "$(dirname "$0")/../../.."
export REPO=$PWD
source scripts/hpc/jubail/env.sh
mkdir -p logs

read -r -a names <<<"$COMPILERS"
last=$((${#names[@]} - 1))
extra=()
[[ -n ${PARTITION:-} ]] && extra+=(--partition="$PARTITION")
[[ -n ${TIME:-} ]] && extra+=(--time="$TIME")

sweep_id=$(sbatch --parsable --export=ALL --array="0-$last" "${extra[@]}" \
    scripts/hpc/jubail/sweep.sbatch)
agg_id=$(sbatch --parsable --export=ALL --dependency="afterany:$sweep_id" \
    scripts/hpc/jubail/aggregate.sbatch)
echo "sweep array $sweep_id (${names[*]}), aggregate $agg_id"
echo "watch: squeue -u ${USER:-$(whoami)}    logs: $REPO/logs/"
