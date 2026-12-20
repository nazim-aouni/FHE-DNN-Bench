#!/bin/bash
# One-time setup of ANT-ACE (CGO'25) on Jubail, without containers. On a login node:
#   bash "Slurm scripts/setup_ant_ace.sh"
# Installs under $SCRATCH: a conda-forge environment $SCRATCH/envs/fhe-ant-ace (compilers,
# CMake, protobuf, GMP, NTL, nlohmann-json, OpenSSL, pybind11; ~700 MB) with onnx and
# this framework, and builds ANT-ACE (commit 929e9b62, code in compilers/ant_ace/src)
# into compilers/ant_ace/src/release, as upstream's build_cmplr.sh does.
# Build: ~30-60 min with BUILD_JOBS=8. Rerunning resumes.
: "${ACE_ENV:=$SCRATCH/envs/fhe-ant-ace}"
source "$(dirname "$0")/_setup_common.sh"
need_src ant_ace
need_graphs
# GCC 13, as in upstream's Ubuntu 24.04 image: GCC 15 (conda-forge's default) rejects
# ANT-ACE's headers (std::find without <algorithm>).
mamba_env "$ACE_ENV" python=3.11 "gcc_linux-64=13.*" "gxx_linux-64=13.*" make cmake ninja \
    "libprotobuf" "protobuf" gmp ntl nlohmann_json openssl pybind11 libtool
python -m pip install -q "onnx>=1.14" "onnxruntime>=1.15"
python -m pip install -q -e "$REPO"
ACE_ROOT=$REPO/compilers/ant_ace/src
cd "$ACE_ROOT"
# Same configuration as scripts/build_cmplr.sh, with a bounded job count.
# A build tree configured with another compiler is started over.
cxx_id="$("${CXX:-c++}" --version | head -1)"
[[ "$(cat release/.fdb_cxx 2>/dev/null)" == "$cxx_id" ]] || rm -rf release
mkdir -p release && echo "$cxx_id" > release/.fdb_cxx
cmake -S fhe-cmplr -B release -DFHE_WITH_SRC="air-infra;nn-addon" -DBUILD_UNITTEST=OFF \
    -DAIR_BUILD_EXAMPLE=OFF -DBUILD_BENCH=OFF -DCMAKE_BUILD_TYPE=Release \
    -DAIR_CODE_CHECK=OFF -DNN_CODE_CHECK=OFF -DFHE_CODE_CHECK=OFF \
    -DCMAKE_PREFIX_PATH="$CONDA_PREFIX"
cmake --build release -j"$BUILD_JOBS"
cmake --install release --prefix "$ACE_ROOT/ace_cmplr"
test -x release/driver/fhe_cmplr
test -d release/rtlib/build || { echo "no release/rtlib/build after the build" >&2; exit 1; }
cd "$REPO"
export COMPILER=ant_ace; source "Slurm scripts/compiler_env.sh"
# LeNet: ANT-ACE does not take the MLP (support.yaml). Needs ~10+ GB of RAM; on a login
# node with less, the check is killed and only warns.
smoke ant_ace t2_lenet5_mnist fixed:orion-lenet ant
echo "ANT-ACE ready: env $ACE_ENV, build $ACE_ROOT/release"
