#!/bin/bash
# One-time setup of the GPU training environment for the Orion Table 2 networks.
# Run it on a login node (it needs internet), after setup_orion.sh (which fetches
# Orion's source and the datasets):
#
#   bash "Slurm scripts/setup_train_gpu.sh"                          # pip PyTorch (CUDA)
#   TORCH_MODULE=<module> bash "Slurm scripts/setup_train_gpu.sh"    # the cluster's PyTorch
#
# Training is cleartext PyTorch: Orion's model classes are used from its source tree,
# without building its Lattigo (FHE) library, which training never loads.
#
# PyTorch with CUDA: either a cluster module (no download; see 'module avail pytorch'
# and pass its name in TORCH_MODULE), or the PyPI wheels, about 2.5-3 GB with their
# CUDA libraries (into $SCRATCH, never /home).
: "${TRAIN_VENV:=$SCRATCH/envs/fhe-train-gpu}"
: "${TORCH_MODULE:=}"
: "${PYTHON:=python3}"
set -euo pipefail
cd "$(dirname "$0")"
cd "$(git rev-parse --show-toplevel)"
REPO=$PWD
export TMPDIR="$SCRATCH/tmp" PIP_CACHE_DIR="$SCRATCH/.cache/pip"
mkdir -p "$TMPDIR" "$PIP_CACHE_DIR"

[[ -f compilers/orion/src/orion/__init__.py ]] || {
    echo "no Orion source in compilers/orion/src: run setup_orion.sh first" >&2; exit 1; }

if [[ -n $TORCH_MODULE ]]; then
    module load "$TORCH_MODULE"
    PYTHON=python3
fi
py_ok() { "$PYTHON" -c 'import sys; sys.exit(not (3, 9) <= sys.version_info[:2] <= (3, 12))' 2>/dev/null; }
if ! py_ok && [[ $PYTHON == python3 && -z $TORCH_MODULE ]]; then
    module load python/3.11.3 2>/dev/null || true
fi
py_ok || { echo "$PYTHON is $("$PYTHON" --version 2>&1); need Python 3.9-3.12" >&2; exit 1; }

if [[ -n $TORCH_MODULE ]]; then
    # The module's PyTorch is seen through --system-site-packages.
    [[ -d $TRAIN_VENV ]] || "$PYTHON" -m venv --system-site-packages "$TRAIN_VENV"
    source "$TRAIN_VENV/bin/activate"
    python -m pip install --upgrade pip
else
    [[ -d $TRAIN_VENV ]] || "$PYTHON" -m venv "$TRAIN_VENV"
    source "$TRAIN_VENV/bin/activate"
    python -m pip install --upgrade pip
    python -c "import torch" 2>/dev/null || python -m pip install torch torchvision
fi

# Orion's Python dependencies (not its FHE library), then this framework.
python -m pip install "PyYAML>=6.0" "tqdm>=4.66" "scipy>=1.7,<=1.14.1" matplotlib h5py \
    certifi rich opt-einsum "pydantic>=2.5" "typer>=0.12"
python -c "import torchvision" 2>/dev/null || python -m pip install torchvision
python -m pip install --no-deps -e .
site=$(python -c "import sysconfig; print(sysconfig.get_paths()['purelib'])")
echo "$REPO/compilers/orion/src" > "$site/orion_source.pth"

python - <<'PY'
import torch, orion.models, fhe_dnn_bench
cuda = torch.version.cuda
print(f"torch {torch.__version__}, CUDA build {cuda}, Orion models importable")
if cuda is None:
    raise SystemExit("this PyTorch has no CUDA support: use the PyPI wheels or a CUDA module")
PY
echo
echo "Setup done. Environment: $TRAIN_VENV"
echo "Next: bash \"Slurm scripts/submit_train_table2.sh\""
