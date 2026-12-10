# Fhelipe at the pinned submodule commit. Mirrors the upstream Dockerfile
# (clang-15 + Go + SCons), without the dataset downloads.
# The nested submodules (backend/aws-cppwrapper-lattigo and its lattigo fork)
# must be checked out first: git submodule update --init --recursive
# Build from the repository root:
#   docker build -f compilers/fhelipe/Dockerfile -t fhe-dnn-bench/fhelipe:latest .
ARG BASE_IMAGE=fhe-dnn-bench/base:latest
FROM ${BASE_IMAGE}

RUN apt-get update && apt-get install -y --no-install-recommends clang-15 golang scons \
    && rm -rf /var/lib/apt/lists/*

# The frontend pins torch~=1.13, which has no wheels for the base image's
# Python 3.12, so Fhelipe and the harness get their own Python 3.10 env.
RUN pip install --no-cache-dir uv \
    && uv python install 3.10 \
    && uv venv /opt/fhelipe-env --python 3.10
ENV VIRTUAL_ENV=/opt/fhelipe-env \
    PATH=/opt/fhelipe-env/bin:$PATH

COPY compilers/fhelipe/src /opt/fhelipe
WORKDIR /opt/fhelipe
# src/include/io_utils.h uses std::unordered_map without including it, which
# newer libstdc++ (Ubuntu 24.04) no longer pulls in transitively; force-include it.
RUN test -n "$(ls -A backend/aws-cppwrapper-lattigo/lattigo)" \
    && uv pip install --no-cache -e frontend/ -e "/bench[analysis]" \
    && cd backend && scons lib && scons deps --no-deps-pull \
    && CXX="clang++-15 -include unordered_map" scons -j"$(nproc)" --release \
    && test -x release/compile
WORKDIR /bench

ENV FHELIPE_ROOT=/opt/fhelipe
COPY compilers/fhelipe /bench/compilers/fhelipe
RUN rm -rf /bench/compilers/fhelipe/src
