# Concrete ML, installed from PyPI at the version matching the pinned tag (v1.9.0).
# The submodule is kept for provenance and example harvesting; it is not built.
# Build from the repository root:
#   docker build -f compilers/concrete_ml/Dockerfile -t fhe-dnn-bench/concrete_ml:latest .
ARG BASE_IMAGE=fhe-dnn-bench/base:latest
FROM ${BASE_IMAGE}

ARG CONCRETE_ML_VERSION=1.9.0
RUN pip install --no-cache-dir "concrete-ml==${CONCRETE_ML_VERSION}" \
    && python -c "import concrete.ml; print('concrete-ml', concrete.ml.__version__)"

COPY compilers/concrete_ml /bench/compilers/concrete_ml
RUN rm -rf /bench/compilers/concrete_ml/src
