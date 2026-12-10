# HEIR at the pinned submodule commit, built from source with Bazel.
# Build from the repository root:
#   docker build -f compilers/heir/Dockerfile -t fhe-dnn-bench/heir:latest .
ARG BASE_IMAGE=fhe-dnn-bench/base:latest
FROM ${BASE_IMAGE}

ARG GO_VERSION=1.26.12
ARG BAZELISK_VERSION=v1.31.0
RUN apt-get update && apt-get install -y --no-install-recommends clang lld \
    && rm -rf /var/lib/apt/lists/* \
    && curl -fsSL "https://go.dev/dl/go${GO_VERSION}.linux-amd64.tar.gz" | tar -C /usr/local -xz \
    && curl -fsSL -o /usr/local/bin/bazel \
       "https://github.com/bazelbuild/bazelisk/releases/download/${BAZELISK_VERSION}/bazelisk-linux-amd64" \
    && chmod +x /usr/local/bin/bazel
ENV PATH=/usr/local/go/bin:$PATH \
    GOTOOLCHAIN=local

COPY compilers/heir/src /opt/heir
WORKDIR /opt/heir
# .bazelversion pins Bazel; the LLVM build makes this step long (tens of minutes).
RUN bazel build -c opt //tools:heir-opt //tools:heir-translate \
    && install -m 0755 bazel-bin/tools/heir-opt bazel-bin/tools/heir-translate /usr/local/bin/ \
    && go mod download \
    && bazel clean --expunge
WORKDIR /bench

COPY compilers/heir /bench/compilers/heir
RUN rm -rf /bench/compilers/heir/src
ENV HEIR_OPT=/usr/local/bin/heir-opt \
    HEIR_TRANSLATE=/usr/local/bin/heir-translate \
    HEIR_GO_SUM=/opt/heir/go.sum
