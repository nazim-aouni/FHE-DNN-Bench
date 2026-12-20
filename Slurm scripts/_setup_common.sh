# Shared by setup_ant_ace.sh, setup_fhelipe.sh and setup_orbit.sh (sourced, not run).
# - goes to the repository root (also under sbatch)
# - makes sure the compiler's code is in compilers/<compiler>/src (unpacked from
#   compilers/<compiler>/src-archive/ if needed)
# - provides micromamba (a 5 MB static binary) to make conda-forge environments under
#   $SCRATCH/envs: Jubail has no system packages for protobuf, NTL, MLIR, ...
set -euo pipefail
if [[ -n ${SLURM_JOB_ID:-} ]]; then cd "${SLURM_SUBMIT_DIR:-.}"; else cd "$(dirname "${BASH_SOURCE[1]}")"; fi
cd "$(git rev-parse --show-toplevel 2>/dev/null || echo ..)"
[[ -f pyproject.toml ]] || { echo "run this from inside the fhe-dnn-bench repository" >&2; exit 1; }
REPO=$PWD
: "${MAMBA_ROOT_PREFIX:=$SCRATCH/micromamba}"
: "${BUILD_JOBS:=8}"     # login nodes cap processes per user (ulimit -u)
export MAMBA_ROOT_PREFIX TMPDIR="$SCRATCH/tmp" PIP_CACHE_DIR="$SCRATCH/.cache/pip"
export GOPATH="$SCRATCH/go" GOMODCACHE="$SCRATCH/go/pkg/mod" GOCACHE="$SCRATCH/.cache/go-build"
export GOTOOLCHAIN=local GOFLAGS="${GOFLAGS:--p=4}" GOMAXPROCS="${GOMAXPROCS:-4}"
export OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
# CMake 4 (conda-forge's default) refuses projects with cmake_minimum_required < 3.5
# (gflags 2.2.2, older bundled dependencies); this lets them configure as with CMake 3.
export CMAKE_POLICY_VERSION_MINIMUM=3.5
mkdir -p "$TMPDIR" "$PIP_CACHE_DIR" "$GOPATH" "$GOCACHE" "$SCRATCH/envs"

# need_src <compiler>: compilers/<compiler>/src must hold the code. It ships as
# compilers/<compiler>/src-archive/*.tar.xz.partNN (compilers/unpack_sources.sh unpacks
# it); without the archive, fetch_compilers.sh clones the same commits.
need_src() {
    local c=$1
    if ! bash "$REPO/compilers/unpack_sources.sh" "$c"; then
        echo "$c: no archive, cloning the pinned commits (fetch_compilers.sh)"
        bash "$REPO/Slurm scripts/fetch_compilers.sh" "$c"
    fi
    [[ -n $(ls -A "$REPO/compilers/$c/src") ]] || { echo "no code in compilers/$c/src" >&2; exit 1; }
}

# micromamba, then `mamba_env <prefix> <packages...>` creates or updates an environment.
# micromamba comes from conda-forge itself (the channel the environments need anyway).
MICROMAMBA_URL=${MICROMAMBA_URL:-https://conda.anaconda.org/conda-forge/linux-64/micromamba-2.10.0-0.tar.bz2}
MAMBA_EXE=${MAMBA_EXE:-$(command -v micromamba || echo "$SCRATCH/tools/micromamba/bin/micromamba")}
if [[ ! -x $MAMBA_EXE ]]; then
    mkdir -p "$SCRATCH/tools/micromamba"
    curl -fsSL "$MICROMAMBA_URL" | tar -xj -C "$SCRATCH/tools/micromamba" bin/micromamba
    MAMBA_EXE=$SCRATCH/tools/micromamba/bin/micromamba
fi
export MAMBA_EXE
mamba_env() {
    local prefix=$1; shift
    if [[ -d $prefix/conda-meta ]]; then
        "$MAMBA_EXE" install -y -q -p "$prefix" -c conda-forge "$@"
    else
        "$MAMBA_EXE" create -y -q -p "$prefix" -c conda-forge "$@"
    fi
    set +u; eval "$("$MAMBA_EXE" shell hook -s bash)"; micromamba activate "$prefix"; set -u
}

# The Table 2 networks as framework graphs (data/models/*-graph-*.npz): every compiler
# but Orion reads them. Made once in the Orion environment (it has torch and the weights).
need_graphs() {
    if ! ls "$REPO"/data/models/t2_resnet50_imagenet_silu-graph-*.npz >/dev/null 2>&1; then
        echo "exporting the Table 2 graphs in the Orion environment"
        (source "$SCRATCH/envs/fhe-orion/bin/activate" && python scripts/export_table2_graphs.py)
    fi
}

# smoke <compiler> <bench> <params> <backend>: one encrypted run outside results/.
smoke() {
    local check="$TMPDIR/$1-setup-check"
    rm -rf "$check"
    python -m fhe_dnn_bench.harness --compiler "$1" --bench "$2" --params "$3" --backend "$4" \
        --runs 1 --max-runs 1 --min-time 0 --out "$check" || true
    local status
    status=$(python -c "import json,glob,sys; print(json.load(open(glob.glob(sys.argv[1]+'/*.json')[0]))['status'])" \
        "$check" 2>/dev/null || echo "no record")
    echo "$1 check run ($2): $status"
    if [[ $status != ok ]]; then
        echo "WARNING: the check run did not succeed; the build is done. Its record and log:" >&2
        echo "  $check  (write this in the run log; the small job reruns the row with its own memory)" >&2
    fi
}
