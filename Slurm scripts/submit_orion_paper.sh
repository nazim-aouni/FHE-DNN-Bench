#!/bin/bash
# Submit the Orion-paper evaluation on Jubail, then aggregation once every task ends.
#
#   bash "Slurm scripts/submit_orion_paper.sh"
#   PARALLEL=2 bash "Slurm scripts/submit_orion_paper.sh"       # fewer nodes at once
#   INDICES=0,1 bash "Slurm scripts/submit_orion_paper.sh"      # rerun chosen tasks only
#   CONSTRAINT=<feature> INDICES=0 bash "Slurm scripts/submit_orion_paper.sh"
#       e.g. ResNet-18 on a 1 TB Bergamo node if it ran out of memory on a 480 GB node
#       (list the node features with: sinfo -o "%20N %f")
set -euo pipefail
# Find the repository root. Under `sbatch`, $0 is Slurm's copy of this script in its
# spool directory, so start from the submission directory instead and walk up.
start=$(dirname "$0")
[[ -n ${SLURM_JOB_ID:-} ]] && start=${SLURM_SUBMIT_DIR:-$PWD}
cd "$start"
until [[ -f scripts/hpc/jubail/env.sh ]]; do
    [[ $PWD == / ]] && { echo "cannot find the fhe-dnn-bench repository from $start" >&2; exit 1; }
    cd ..
done
export REPO=$PWD
export SWEEP=${SWEEP:-$REPO/configs/sweeps/orion-paper.yaml}
source scripts/hpc/jubail/env.sh
mkdir -p logs

# Without containers (default when it exists): the Python environment that
# setup_orion.sh makes. Set USE_IMAGES=1 to use orion.sif/base.sif instead.
: "${ORION_VENV:=$SCRATCH/envs/fhe-orion}"
if [[ -z ${USE_IMAGES:-} && -x $ORION_VENV/bin/python ]]; then
    export ORION_VENV
    echo "using the Python environment $ORION_VENV (no containers)"
    count=$("$ORION_VENV/bin/python" scripts/run_all.py --sweep "$SWEEP" --count)
else
    unset ORION_VENV
    # The sweep needs orion.sif, the aggregation base.sif. Fetch whichever is missing
    # (one-time setup of docs/RUNNING.md section 4.3) from the GHCR account of this checkout.
    missing=()
    for image in base orion; do
        [[ -f $SIF_DIR/$image.sif ]] || missing+=("$image")
    done
    if (( ${#missing[@]} )); then
        owner=$(git remote get-url origin 2>/dev/null | sed -nE 's#.*github\.com[:/]([^/]+)/.*#\1#p')
        export GHCR_OWNER=${GHCR_OWNER:-$owner}
        echo "missing in $SIF_DIR: ${missing[*]}; pulling from ghcr.io/$GHCR_OWNER"
        # pull_images.sh always pulls base too; COMPILERS limits the rest to orion.
        SIF_DIR=$SIF_DIR COMPILERS=orion bash scripts/hpc/jubail/pull_images.sh || {
            echo "could not create the images in $SIF_DIR. Run setup_orion.sh to work" >&2
            echo "without containers, or if the GHCR packages are private, run" >&2
            echo "  singularity remote login -u <github-user> docker://ghcr.io" >&2
            echo "on a login node first, or set GHCR_OWNER; see docs/RUNNING.md section 4.3." >&2
            exit 1
        }
    fi
    # Number of configurations, read from the sweep inside the Orion image.
    count=$(in_image orion python scripts/run_all.py --sweep "${SWEEP/#$REPO//bench}" --count)
fi
array=${INDICES:-0-$((count - 1))}%${PARALLEL:-4}
extra=()
[[ -n ${CONSTRAINT:-} ]] && extra+=(--constraint="$CONSTRAINT")
[[ -n ${MEM:-} ]] && extra+=(--mem="$MEM")   # e.g. MEM=32G for the small networks

sweep_id=$(sbatch --parsable --export=ALL --array="$array" "${extra[@]}" \
    "Slurm scripts/orion_paper.sbatch")
if [[ -n ${ORION_VENV:-} ]]; then
    agg_id=$(sbatch --parsable --export=ALL --dependency="afterany:$sweep_id" \
        --job-name=fhe-aggregate --partition=compute --cpus-per-task=4 --time=00:30:00 \
        --output=logs/%x-%j.out \
        --wrap "source '$ORION_VENV/bin/activate' && cd '$REPO' && python scripts/aggregate.py --raw '$OUT'")
else
    agg_id=$(sbatch --parsable --export=ALL --dependency="afterany:$sweep_id" \
        scripts/hpc/jubail/aggregate.sbatch)
fi
echo "orion-paper: $count configurations, array $sweep_id ($array), aggregate $agg_id"
echo "watch:   squeue -u ${USER:-$(whoami)}"
echo "results: tail -f $OUT/orion/results.jsonl      logs: $REPO/logs/"
