#!/bin/bash
# Convert the compiler images to Singularity/Apptainer files. Run once, on a login node.
#
#   GHCR_OWNER=<github-user> bash scripts/hpc/jubail/pull_images.sh
#
# Images come from the GitHub Container Registry, where docker-ci.yml pushes them. If the
# packages are private, run `apptainer remote login -u <github-user> docker://ghcr.io` first
# (password: a GitHub token with read:packages).
# HElayers is never pushed (its license forbids redistribution): build it with Docker on
# your own machine, `docker save fhe-dnn-bench/helayers:latest -o helayers.tar`, copy the tar
# to $SIF_DIR, and this script converts it.
set -euo pipefail
source "$(dirname "$0")/env.sh"
: "${GHCR_OWNER:?set GHCR_OWNER to the GitHub account that ran docker-ci}"
mkdir -p "$SIF_DIR"
cd "$SIF_DIR"

for name in base $COMPILERS; do
    [[ -f $name.sif ]] && { echo "have $name.sif"; continue; }
    if [[ $name == helayers ]]; then
        if [[ -f helayers.tar ]]; then
            "$CONTAINER" build helayers.sif docker-archive://helayers.tar
        else
            echo "skip helayers: copy helayers.tar (docker save) to $SIF_DIR first" >&2
        fi
        continue
    fi
    "$CONTAINER" pull "$name.sif" "docker://ghcr.io/$GHCR_OWNER/fhe-dnn-bench/$name:latest"
done

# HEIR runs `go run` on the code it generates: fetch its Go modules once, here, because
# compute nodes may have no internet access.
if [[ -f heir.sif ]]; then
    in_image heir bash -c 'cd /opt/heir && go mod download'
fi
ls -lh "$SIF_DIR"
