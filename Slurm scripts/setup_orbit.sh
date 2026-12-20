#!/bin/bash
# One-time setup of Orbit (USENIX Security'26) on Jubail, without containers. On a login node:
#   bash "Slurm scripts/setup_orbit.sh"
# Installs under $SCRATCH: a conda-forge environment $SCRATCH/envs/fhe-orbit with
# clang/LLVM/MLIR 18 (DaCapo's front end, instead of building LLVM from source), Go >= 1.25
# (Orbit's Lattigo), CMake (~1.2 GB), CPU-only torch (~200 MB), gurobipy, networkx, einops
# and this framework; then builds, in compilers/orbit/src (commit ec4c2a3e):
#   SEAL 4.0 -> .deps/seal-install, patched DaCapo/Hecate -> frontend/dacapo/build,
#   patched Lattigo -> backend/lattigo/lowering/fhe_binary.
# Orbit's bootstrap placement solves ILPs with Gurobi. The pip licence is size-limited
# and fails on the Table 2 networks (error 10010): put an academic licence (free at
# gurobi.com for university users) in $SCRATCH/gurobi.lic or export GRB_LICENSE_FILE.
# Without it this script ends with status 3 and the Orbit rows fail at compile.
: "${ORBIT_ENV:=$SCRATCH/envs/fhe-orbit}"
source "$(dirname "$0")/_setup_common.sh"
need_src orbit
need_graphs
# GCC 13's libstdc++ (upstream builds on Ubuntu 24.04); conda-forge's default GCC 15
# headers reject code that older ones accepted.
mamba_env "$ORBIT_ENV" python=3.11 "clangxx=18" "clang=18" "llvmdev=18.1" "mlir=18.1" \
    "gcc_linux-64=13.*" "gxx_linux-64=13.*" cmake ninja make "go>=1.25"
go version
python -m pip install -q torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -q gurobipy networkx joblib matplotlib more-itertools einops
python -m pip install -q -e "$REPO"
ORBIT_ROOT=$REPO/compilers/orbit/src
cd "$ORBIT_ROOT"
# SEAL 4.0
if [[ ! -f .deps/seal-install/lib/cmake/SEAL-4.0/SEALConfig.cmake ]]; then
    # CMAKE_INSTALL_LIBDIR=lib: on RHEL, GNUInstallDirs picks lib64, and the paths below
    # (SEAL_DIR) expect lib.
    cmake -S .deps/SEAL -B .deps/SEAL/build -DCMAKE_INSTALL_PREFIX="$ORBIT_ROOT/.deps/seal-install" \
        -DCMAKE_INSTALL_LIBDIR=lib \
        -DSEAL_USE_MSGSL=OFF -DSEAL_USE_ZLIB=OFF -DSEAL_USE_ZSTD=OFF
    cmake --build .deps/SEAL/build -j"$BUILD_JOBS" && cmake --install .deps/SEAL/build
fi
# DaCapo/Hecate with Orbit's patch
(cd frontend && ./patch_dacapo.sh)
cmake -G Ninja -S frontend/dacapo -B frontend/dacapo/build -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_C_COMPILER=clang -DCMAKE_CXX_COMPILER=clang++ \
    -DMLIR_DIR="$CONDA_PREFIX/lib/cmake/mlir" -DLLVM_DIR="$CONDA_PREFIX/lib/cmake/llvm" \
    -DSEAL_DIR="$ORBIT_ROOT/.deps/seal-install/lib/cmake/SEAL-4.0"
ninja -C frontend/dacapo/build -j"$BUILD_JOBS"
python -m pip install -q frontend/dacapo/python/hecate frontend/dacapo/python/poly
# Lattigo with Orbit's patch
(cd backend && ./patch_lattigo.sh)
(cd backend/lattigo && go mod tidy && cd lowering && go build -o fhe_binary ./fhe)
test -x backend/lattigo/lowering/fhe_binary
cd "$REPO"
export COMPILER=orbit; source "Slurm scripts/compiler_env.sh"
python - <<'PY'
import compilers.orbit.driver as d
import sys
ok = d.gurobi_unrestricted()
print("Gurobi licence:", "unrestricted (OK)" if ok else "SIZE-LIMITED: Orbit rows will fail")
sys.exit(0 if ok else 3)
PY
# Orbit does not take the MNIST rows; the smallest it takes is ResNet-20 (minutes to compile).
python compilers/orbit/frontend/trace_orbit.py --help >/dev/null
echo "Orbit ready: env $ORBIT_ENV, sources $ORBIT_ROOT"
