#!/bin/bash
# One-time setup of Orion on Jubail, without containers. Run it on a login node (it
# needs internet access), from anywhere inside the repository:
#
#   bash "Slurm scripts/setup_orion.sh"
#
# It installs, under $SCRATCH (nothing goes to /home):
#   - Orion's source at the commit pinned by this repository (compilers/orion/src)
#   - Go 1.23 (Orion compiles its Lattigo backend with it), if no Go >= 1.23 is found
#   - a Python virtual environment with CPU-only PyTorch, Orion and this framework
# Downloads: about 300 MB (CPU PyTorch, not the 2-3 GB CUDA build), 70 MB for Go and
# about 470 MB of datasets (MNIST, CIFAR-10, Tiny ImageNet) and 180 MB of torchvision
# weights. Rerunning skips what is there.
# If the Go build cannot reach proxy.golang.org, rerun with GOPROXY=direct.
#
# Override any of these by exporting it first:
: "${ORION_VENV:=$SCRATCH/envs/fhe-orion}"   # the Python environment
: "${GO_ROOT:=$SCRATCH/tools/go}"            # where Go is unpacked if needed
: "${PYTHON:=python3}"                       # Orion needs Python 3.9-3.12
ORION_COMMIT=6dd80795a2900de2d46509a66de542c6b8b269b8  # compilers/registry.yaml
GO_VERSION=1.23.4
set -euo pipefail
# Under sbatch, $0 is a copy in /var/spool/slurmd: start from the submit directory instead.
if [[ -n ${SLURM_JOB_ID:-} ]]; then cd "${SLURM_SUBMIT_DIR:-.}"; else cd "$(dirname "$0")"; fi
cd "$(git rev-parse --show-toplevel)"
[[ -f pyproject.toml || -f setup.py ]] || { echo "run this from inside the repository" >&2; exit 1; }
REPO=$PWD
export TMPDIR="$SCRATCH/tmp" PIP_CACHE_DIR="$SCRATCH/.cache/pip"
export GOPATH="$SCRATCH/.cache/go" GOCACHE="$SCRATCH/.cache/go-build"
mkdir -p "$TMPDIR" "$PIP_CACHE_DIR" "$GOPATH" "$GOCACHE"

# A C compiler for cgo (Orion's Go backend is built as a shared library).
module load gcc 2>/dev/null || true
command -v gcc >/dev/null || { echo "gcc not found: try 'module avail gcc'" >&2; exit 1; }

# Python 3.9-3.12. The system python3 on Jubail is 3.6, so load a module if needed.
py_ok() { "$PYTHON" -c 'import sys; sys.exit(not (3, 9) <= sys.version_info[:2] <= (3, 12))' 2>/dev/null; }
if ! py_ok && [[ $PYTHON == python3 ]]; then
    module load python/3.11.3 2>/dev/null || true
fi
if ! py_ok; then
    echo "$PYTHON is $("$PYTHON" --version 2>&1); Orion needs Python 3.9-3.12." >&2
    echo "Load one first, e.g. 'module avail python' then 'module load python/3.11'," >&2
    echo "or point PYTHON at one: PYTHON=/path/to/python3.11 bash \"Slurm scripts/setup_orion.sh\"" >&2
    exit 1
fi

# 1. Orion's source at the pinned commit.
#    A plain copy of the source (no .git, e.g. copied with scp) is used as it is.
src=compilers/orion/src
if [[ ( -f $src/pyproject.toml || -f $src/setup.py ) && ! -e $src/.git ]]; then
    echo "orion source: copied folder $src (not a git checkout; commit not verified)"
else
    if [[ ! -e $src/.git ]]; then
        rmdir "$src" 2>/dev/null || true   # the empty submodule folder, if any
        git clone --filter=blob:none https://github.com/baahl-nyu/orion.git "$src"
    fi
    git -C "$src" fetch --depth 1 origin "$ORION_COMMIT" 2>/dev/null || true
    git -C "$src" checkout --quiet "$ORION_COMMIT"
    echo "orion source: $(git -C "$src" rev-parse HEAD)"
fi

# 2. Go >= 1.23.
go_ok() { command -v go >/dev/null && go version | grep -Eq 'go1\.(2[3-9]|[3-9][0-9])'; }
if ! go_ok; then
    if [[ ! -x $GO_ROOT/bin/go ]]; then
        mkdir -p "$(dirname "$GO_ROOT")"
        curl -fsSL "https://go.dev/dl/go${GO_VERSION}.linux-amd64.tar.gz" \
            | tar -C "$(dirname "$GO_ROOT")" -xz
        [[ $(dirname "$GO_ROOT")/go == "$GO_ROOT" ]] || mv "$(dirname "$GO_ROOT")/go" "$GO_ROOT"
    fi
    export PATH="$GO_ROOT/bin:$PATH"
fi
export GOTOOLCHAIN=local
# Login nodes cap a user at ~128 processes+threads (ulimit -u); Go's default of one
# compile job per core (56) with several threads each exceeds it ("newosproc").
export GOFLAGS="${GOFLAGS:--p=4}" GOMAXPROCS="${GOMAXPROCS:-4}"
go version

# 3. Python environment: CPU PyTorch, Orion (builds the Go library), this framework.
[[ -d $ORION_VENV ]] || "$PYTHON" -m venv "$ORION_VENV"
source "$ORION_VENV/bin/activate"
python -m ensurepip --upgrade >/dev/null 2>&1 || true
python -m pip install --upgrade pip
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
python -m pip install "./$src"
python -m pip install -e ".[analysis]"

# Few BLAS threads: OpenBLAS starts one per core and hits the login node's ulimit -u.
export OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4

# 4. Datasets of Table 2, once: MNIST (~60 MB), CIFAR-10 (~170 MB), Tiny ImageNet
#    (~240 MB), into data/datasets (or $FHE_BENCH_DATASETS). ImageNet is not downloaded:
#    its rows use one synthetic 224x224 image, as Orion's own example does.
python -c "from fhe_dnn_bench.models import orion_native as o; o.download_datasets()"
#    torchvision's pretrained ResNet-34/50 (ImageNet rows, ~180 MB), stored under
#    Orion's layer names in data/weights/.
TORCH_HOME="$SCRATCH/.cache/torch" python scripts/train_table2.py --fetch-torchvision

# 5. Check: import, then one tiny encrypted run (a few seconds) outside results/.
python -c "import orion, fhe_dnn_bench; print('orion', orion.__version__, 'OK')"
check="$TMPDIR/orion-setup-check"
rm -rf "$check"
python -m fhe_dnn_bench.harness --compiler orion --bench tiny_mlp --params fixed:P-small \
    --runs 1 --max-runs 1 --min-time 0 --out "$check"
status=$(python -c "import json,glob,sys; print(json.load(open(glob.glob(sys.argv[1]+'/*.json')[0]))['status'])" \
    "$check")
[[ $status == ok ]] || { echo "check run: status '$status' (see above)" >&2; exit 1; }
echo
echo "Setup done. Environment: $ORION_VENV"
echo "Next: bash \"Slurm scripts/setup_train_gpu.sh\" (GPU training environment)"
