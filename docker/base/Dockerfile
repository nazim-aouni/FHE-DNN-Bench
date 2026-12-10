# Shared base image: OS toolchain, Python and the fhe-dnn-bench harness.
# Build from the repository root:
#   docker build -f docker/base/Dockerfile -t fhe-dnn-bench/base:latest .
FROM ubuntu:24.04

ARG DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential cmake ninja-build pkg-config git curl wget ca-certificates \
        python3 python3-venv python3-pip python3-dev \
        libgmp-dev libssl-dev \
        time util-linux numactl \
    && rm -rf /var/lib/apt/lists/*

ENV VIRTUAL_ENV=/opt/venv \
    PATH=/opt/venv/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    FHE_BENCH_IN_CONTAINER=1
RUN python3 -m venv $VIRTUAL_ENV && pip install --no-cache-dir --upgrade pip

# The repository is copied here and also bind-mounted at run time, so the
# editable install always resolves to the checked-out harness and specs.
WORKDIR /bench
COPY pyproject.toml README.md LICENSE ./
COPY utils ./utils
RUN pip install --no-cache-dir -e ".[analysis]"
COPY benchmarks ./benchmarks
COPY configs ./configs
COPY compilers/registry.yaml ./compilers/registry.yaml
COPY scripts ./scripts

ENTRYPOINT ["python", "-m", "fhe_dnn_bench.harness"]
