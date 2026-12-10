# ANT-ACE at the pinned submodule commit. Mirrors docker/Dockerfile.dev upstream,
# without the CIFAR downloads (inputs come from the benchmark specs).
# Build from the repository root:
#   docker build -f compilers/ant_ace/Dockerfile -t fhe-dnn-bench/ant_ace:latest .
ARG BASE_IMAGE=fhe-dnn-bench/base:latest
FROM ${BASE_IMAGE}

RUN apt-get update && apt-get install -y --no-install-recommends \
        clang-15 nlohmann-json3-dev libprotobuf-dev protobuf-compiler libtool \
        libgmp3-dev libomp5 libomp-dev libntl-dev pybind11-dev \
    && rm -rf /var/lib/apt/lists/*

COPY compilers/ant_ace/src /app
WORKDIR /app
# Same configuration as scripts/build_cmplr.sh, with a bounded job count:
# the upstream script's unbounded `-j` runs out of memory on small hosts.
ARG BUILD_JOBS=4
# onnx is needed by the benchmark implementations (ONNX export).
RUN pip install --no-cache-dir "onnx>=1.14" "onnxruntime>=1.15" \
    && cmake -S fhe-cmplr -B release -DFHE_WITH_SRC="air-infra;nn-addon" -DBUILD_UNITTEST=OFF \
       -DAIR_BUILD_EXAMPLE=OFF -DBUILD_BENCH=OFF -DCMAKE_BUILD_TYPE=Release \
       -DAIR_CODE_CHECK=OFF -DNN_CODE_CHECK=OFF -DFHE_CODE_CHECK=OFF \
    && cmake --build release -j"${BUILD_JOBS}" \
    && cmake --install release --prefix /app/ace_cmplr \
    && test -x /app/release/driver/fhe_cmplr
WORKDIR /bench

ENV ACE_ROOT=/app ACE_BUILD=/app/release
COPY compilers/ant_ace /bench/compilers/ant_ace
RUN rm -rf /bench/compilers/ant_ace/src
