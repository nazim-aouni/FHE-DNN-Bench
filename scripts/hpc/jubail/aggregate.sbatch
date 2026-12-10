#!/bin/bash
# Tables and plots from all RunRecords; submit.sh starts it after the sweep tasks end.
#SBATCH --job-name=fhe-aggregate
#SBATCH --partition=compute
#SBATCH --cpus-per-task=4
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
source "$REPO/scripts/hpc/jubail/env.sh"

in_image base python scripts/aggregate.py --raw "${OUT/#$REPO//bench}"
