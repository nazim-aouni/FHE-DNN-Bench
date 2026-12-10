#!/bin/bash
# Per-op reference costs on Lattigo for the normalized cost (run once, before aggregating).
#SBATCH --job-name=fhe-microbench
#SBATCH --partition=compute
#SBATCH --nodes=1
#SBATCH --cpus-per-task=128
#SBATCH --exclusive
#SBATCH --mem=0
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
source "$REPO/scripts/hpc/jubail/env.sh"

in_image orion python scripts/microbench.py \
    --profile P-small --profile P-boot-A --profile P-boot-B --threads 1
