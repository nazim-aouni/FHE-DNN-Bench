#!/bin/bash
# One-time setup of Fhelipe (PLDI'24) on Jubail, without containers. On a login node:
#   bash "Slurm scripts/setup_fhelipe.sh"
# Installs under $SCRATCH: a conda-forge environment $SCRATCH/envs/fhe-fhelipe with
# Python 3.10 (its front end pins torch 1.13), clang 15, Go, SCons (~600 MB), CPU-only
# torch 1.13 (~180 MB, not the CUDA build), Fhelipe's front end and this framework, and
# builds Fhelipe (commit 891b3086, code in compilers/fhelipe/src) as its Dockerfile does.
: "${FHELIPE_ENV:=$SCRATCH/envs/fhe-fhelipe}"
source "$(dirname "$0")/_setup_common.sh"
need_src fhelipe
need_graphs
# clang 15 on GCC 12's libstdc++, close to upstream's Ubuntu 22.04 image: conda-forge's
# default GCC 15 headers reject code that older ones accepted.
# CMake < 4 (upstream's Ubuntu 22.04 has 3.22): CMake 4 refuses gflags 2.2.2's
# cmake_minimum_required below 3.5, so `scons lib` built no gflags/glog.
mamba_env "$FHELIPE_ENV" python=3.10 "clangxx=15" "clang=15" "gcc_linux-64=12.*" "gxx_linux-64=12.*" scons \
    "go>=1.21" "cmake>=3.22,<4" ninja make
# conda-forge's `go` is built without cgo (CGO_ENABLED defaults to 0), and Fhelipe's
# Lattigo wrapper is cgo (`import "C"`, -buildmode=c-archive): enable it, with the
# environment's GCC (set as CC by the gcc_linux-64 activation).
export CGO_ENABLED=1 CC="${CC:-x86_64-conda-linux-gnu-cc}"
python -m pip install -q "torch==1.13.1" --index-url https://download.pytorch.org/whl/cpu
FHELIPE_ROOT=$REPO/compilers/fhelipe/src
test -n "$(ls -A "$FHELIPE_ROOT/backend/aws-cppwrapper-lattigo/lattigo")" \
    || { echo "Fhelipe's lattigo submodule is empty in $FHELIPE_ROOT" >&2; exit 1; }
python -m pip install -q -e "$FHELIPE_ROOT/frontend" -e "$REPO"
cd "$FHELIPE_ROOT/backend"
# Two commands, not `a && b`: under set -e a failing `scons lib` must stop the script.
# Both targets always rebuild (AlwaysBuild, ~15 min): skip them once their libraries exist.
have() { ls lib/lib*/"$1" >/dev/null 2>&1; }
if ! { have libglog.a && have libgflags.a && have libgtest_main.a; }; then scons lib; fi
if ! { have liblattigo.a && have libaws-lattigo-cpp.a && have liblatticpp_gowrapper.a; }; then
    scons deps --no-deps-pull
fi
test -f lib/include/glog/logging.h || { echo "scons lib installed no glog" >&2; exit 1; }
# On RHEL, CMake's GNUInstallDirs installs some of these into lib/lib64, but the
# SConstruct only links from lib/lib and $LIBRARY_PATH.
export LIBRARY_PATH="$PWD/lib/lib64:$PWD/lib/lib${LIBRARY_PATH:+:$LIBRARY_PATH}"
# io_utils.h uses std::unordered_map without including it (newer libstdc++).
CXX="clang++ -include unordered_map" scons -j"$BUILD_JOBS" --release
test -x release/compile
cd "$REPO"
export COMPILER=fhelipe; source "Slurm scripts/compiler_env.sh"
smoke fhelipe t2_mlp_mnist fixed:orion-mnist lattigo
echo "Fhelipe ready: env $FHELIPE_ENV, build $FHELIPE_ROOT/backend/release"
