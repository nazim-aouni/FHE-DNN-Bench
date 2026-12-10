# Hecate / DaCapo (corelab-src/dacapo) at the pinned submodule commit: MLIR 18 from
# Ubuntu packages, SEAL 4.0.0 for the HEVM runtime, built with clang-18 and Ninja.
# The proprietary HEaaN runtime is not available, so only the SEAL HEVM is built.
# Build from the repository root (run `git submodule update --init --recursive` first):
#   docker build -f compilers/hecate/Dockerfile -t fhe-dnn-bench/hecate:latest .
ARG BASE_IMAGE=fhe-dnn-bench/base:latest
FROM ${BASE_IMAGE}

RUN apt-get update && apt-get install -y --no-install-recommends \
        clang-18 llvm-18-dev libmlir-18-dev mlir-18-tools zlib1g-dev libzstd-dev \
    && rm -rf /var/lib/apt/lists/*

ARG SEAL_VERSION=v4.0.0
RUN git clone --depth 1 --branch ${SEAL_VERSION} https://github.com/microsoft/SEAL /tmp/seal \
    && cmake -S /tmp/seal -B /tmp/seal/build -G Ninja -DCMAKE_BUILD_TYPE=Release \
       -DCMAKE_C_COMPILER=clang-18 -DCMAKE_CXX_COMPILER=clang++-18 \
       -DCMAKE_INSTALL_PREFIX=/opt/seal40 -DCMAKE_POSITION_INDEPENDENT_CODE=ON \
       -DSEAL_USE_MSGSL=OFF -DSEAL_USE_ZLIB=OFF -DSEAL_USE_ZSTD=OFF \
    && cmake --build /tmp/seal/build && cmake --install /tmp/seal/build && rm -rf /tmp/seal

COPY compilers/hecate/src /opt/dacapo
RUN cmake -S /opt/dacapo -B /opt/dacapo/build -G Ninja -DCMAKE_BUILD_TYPE=Release \
       -DCMAKE_C_COMPILER=clang-18 -DCMAKE_CXX_COMPILER=clang++-18 \
       -DMLIR_DIR=/usr/lib/llvm-18/lib/cmake/mlir -DLLVM_DIR=/usr/lib/llvm-18/lib/cmake/llvm \
       -DCMAKE_PREFIX_PATH=/opt/seal40 \
    && cmake --build /opt/dacapo/build \
    && pip install --no-cache-dir /opt/dacapo/python/hecate
ENV HECATE=/opt/dacapo \
    HECATE_OPT=/opt/dacapo/build/bin/hecate-opt
RUN python -c "import hecate; print('hecate ok')"

COPY compilers/hecate /bench/compilers/hecate
RUN rm -rf /bench/compilers/hecate/src
