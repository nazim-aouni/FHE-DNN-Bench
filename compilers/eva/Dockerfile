# Microsoft EVA at the pinned submodule commit, on SEAL 3.6.4.
# SEAL 3.6.4 and EVA predate GCC 13: <mutex> and <cstdint> are force-included.
# EVA's pinned pybind11 (2.6.1) does not support Python >= 3.11, so EVA and the
# harness get their own Python 3.10 environment.
# Build from the repository root (run `git submodule update --init --recursive` first):
#   docker build -f compilers/eva/Dockerfile -t fhe-dnn-bench/eva:latest .
ARG BASE_IMAGE=fhe-dnn-bench/base:latest
FROM ${BASE_IMAGE}

RUN apt-get update && apt-get install -y --no-install-recommends libprotobuf-dev protobuf-compiler \
    && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir uv \
    && uv python install 3.10 \
    && uv venv /opt/eva-env --python 3.10
ENV VIRTUAL_ENV=/opt/eva-env \
    PATH=/opt/eva-env/bin:$PATH

ARG SEAL_VERSION=v3.6.4
RUN git clone --depth 1 --branch ${SEAL_VERSION} https://github.com/microsoft/SEAL /tmp/seal \
    && cmake -S /tmp/seal -B /tmp/seal/build -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX=/opt/seal36 \
       -DSEAL_THROW_ON_TRANSPARENT_CIPHERTEXT=OFF -DSEAL_USE_MSGSL=OFF -DSEAL_USE_ZLIB=OFF -DSEAL_USE_ZSTD=OFF \
       -DCMAKE_CXX_FLAGS="-include mutex" \
    && cmake --build /tmp/seal/build -j"$(nproc)" && cmake --install /tmp/seal/build && rm -rf /tmp/seal

COPY compilers/eva/src /opt/eva
RUN test -f /opt/eva/third_party/pybind11/CMakeLists.txt \
    && cmake -S /opt/eva -B /opt/eva/build -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH=/opt/seal36 \
       -DPYTHON_EXECUTABLE=/opt/eva-env/bin/python -DCMAKE_CXX_FLAGS="-include cstdint -include mutex" \
    && cmake --build /opt/eva/build -j"$(nproc)" \
    && uv pip install --no-cache psutil numpy -e /opt/eva/build/python -e "/bench[analysis]" \
    && python -c "import eva; print('eva ok')"

COPY compilers/eva /bench/compilers/eva
RUN rm -rf /bench/compilers/eva/src
