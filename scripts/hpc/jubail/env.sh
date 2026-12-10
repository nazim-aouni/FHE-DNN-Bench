# Shared settings for the Jubail (NYU Abu Dhabi) job scripts. Sourced, not executed.
# Override any variable by exporting it before calling submit.sh or sbatch.

: "${REPO:=$SCRATCH/fhe-dnn-bench}"         # checkout of this repository (runs must be on /scratch)
: "${SIF_DIR:=$SCRATCH/fhe-dnn-bench-sif}"  # one <compiler>.sif per compiler, plus base.sif
: "${OUT:=$REPO/results/raw}"               # RunRecords
: "${SWEEP:=$REPO/configs/sweeps/full.yaml}"
: "${COMPILERS:=orion heir ant_ace fhelipe concrete_ml helayers eva hecate}"

# Caches and temporary files go to /scratch, never to /home.
export GOPATH="$SCRATCH/.cache/go" GOCACHE="$SCRATCH/.cache/go-build"
export XDG_CACHE_HOME="$SCRATCH/.cache" TMPDIR="$SCRATCH/tmp"
mkdir -p "$GOPATH" "$GOCACHE" "$TMPDIR" "$OUT"

# Jubail documents Singularity; newer systems ship it as Apptainer. Use whichever exists.
module purge
module load singularity 2>/dev/null || module load apptainer 2>/dev/null || true
CONTAINER=$(command -v apptainer || command -v singularity) || {
    echo "neither apptainer nor singularity found; check 'module avail singularity'" >&2
    exit 1
}

# Run a command inside a compiler image with the repository mounted at /bench.
in_image() {
    local image=$1
    shift
    "$CONTAINER" exec --cleanenv \
        --bind "$REPO:/bench" --bind "$SCRATCH" --pwd /bench \
        --env "GOPATH=$GOPATH,GOCACHE=$GOCACHE,XDG_CACHE_HOME=$XDG_CACHE_HOME,TMPDIR=$TMPDIR" \
        "$SIF_DIR/$image.sif" "$@"
}
