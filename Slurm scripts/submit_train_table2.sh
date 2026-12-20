#!/bin/bash
# Train the 11 Table 2 networks that need trained weights, one GPU each, as a job array.
# Run setup_orion.sh (datasets) and setup_train_gpu.sh (GPU environment) once first.
#
#   bash "Slurm scripts/submit_train_table2.sh"
#   THEN_INFERENCE=1 bash "Slurm scripts/submit_train_table2.sh"
#       also submit the Table 2 inference: each row starts as soon as its own network
#       is trained; the ImageNet rows (torchvision weights) start at once.
#
# Where the GPUs are (defaults: Jubail's public GPU partition, one A100):
#   PARTITION=nvidia  GRES=gpu:a100:1  ACCOUNT=  QOS=  CONSTRAINT=  RESERVATION=
#   TIME=2-00:00:00  EXTRA_OPTS="<any other sbatch options>"
# e.g. a group's condo GPUs:
#   PARTITION=<condo partition> ACCOUNT=<condo account> GRES=gpu:1 bash "Slurm scripts/submit_train_table2.sh"
# Find yours with:  sacctmgr -n show assoc user=$USER format=account%20,partition%20,qos%40
#                   sinfo -o "%20P %30G %12l %6D %N"
#   PARALLEL=8   at most this many trainings at once (the nvidia partition allows 8 GPUs)
#   INDICES=0,3  only these networks (python scripts/train_table2.py --list)
#   FORCE=1      retrain networks that already have weights
set -euo pipefail
cd "$(dirname "$0")/.."
export REPO=$PWD
export TRAIN_VENV=${TRAIN_VENV:-$SCRATCH/envs/fhe-train-gpu}
[[ -x $TRAIN_VENV/bin/python ]] || {
    echo "no training environment at $TRAIN_VENV: run 'bash \"Slurm scripts/setup_train_gpu.sh\"'" >&2
    exit 1
}
mkdir -p logs
if [[ -n ${THEN_INFERENCE:-} && -n ${INDICES:-} ]]; then
    echo "THEN_INFERENCE needs every network in the array: drop INDICES, or submit the" >&2
    echo "inference later with: TRAIN_JOB=<array id> bash \"Slurm scripts/submit_orion_table2.sh\"" >&2
    exit 1
fi

"$TRAIN_VENV/bin/python" scripts/train_table2.py --list
count=$("$TRAIN_VENV/bin/python" scripts/train_table2.py --list | wc -l)
opts=(--partition="${PARTITION:-nvidia}" --gres="${GRES:-gpu:a100:1}" --time="${TIME:-2-00:00:00}")
[[ -n ${ACCOUNT:-} ]] && opts+=(--account="$ACCOUNT")
[[ -n ${QOS:-} ]] && opts+=(--qos="$QOS")
[[ -n ${CONSTRAINT:-} ]] && opts+=(--constraint="$CONSTRAINT")
[[ -n ${RESERVATION:-} ]] && opts+=(--reservation="$RESERVATION")
read -r -a more <<< "${EXTRA_OPTS:-}"   # any other sbatch options
opts+=("${more[@]}")
array=${INDICES:-0-$((count - 1))}%${PARALLEL:-8}

train_id=$(sbatch --parsable --export=ALL --array="$array" "${opts[@]}" \
    "Slurm scripts/train_table2.sbatch")
echo "$train_id" > logs/train_table2.jobid
echo "training: array job $train_id ($array) with ${opts[*]}"
echo "watch:    squeue -u ${USER:-$(whoami)}    logs: $REPO/logs/t2-train-${train_id}_<i>.out"
echo "weights:  ls -l $REPO/data/weights/"

if [[ -n ${THEN_INFERENCE:-} ]]; then
    echo
    TRAIN_JOB=$train_id bash "Slurm scripts/submit_orion_table2.sh"
fi
