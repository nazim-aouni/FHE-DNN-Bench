# Orion at the pinned submodule commit (see compilers/registry.yaml).
# Build from the repository root:
#   docker build -f compilers/orion/Dockerfile -t fhe-dnn-bench/orion:latest .
ARG BASE_IMAGE=fhe-dnn-bench/base:latest
FROM ${BASE_IMAGE}

# go.mod of the Lattigo bindings requires Go >= 1.23.
ARG GO_VERSION=1.23.4
RUN curl -fsSL "https://go.dev/dl/go${GO_VERSION}.linux-amd64.tar.gz" | tar -C /usr/local -xz
ENV PATH=/usr/local/go/bin:$PATH \
    GOTOOLCHAIN=local

COPY compilers/orion/src /opt/orion
# Building the wheel runs tools/build_lattigo.py, which compiles the Go shared library.
RUN pip install --no-cache-dir /opt/orion \
    && python -c "import orion; print('orion', orion.__version__)"

COPY compilers/orion /bench/compilers/orion
RUN rm -rf /bench/compilers/orion/src
