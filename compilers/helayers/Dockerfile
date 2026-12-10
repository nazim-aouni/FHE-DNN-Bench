# IBM HElayers, installed from PyPI (pyhelayers). The source is not public;
# compilers/helayers/src pins the public docs/examples repository for provenance.
# Check the pyhelayers license terms before publishing a built image.
# Build from the repository root:
#   docker build -f compilers/helayers/Dockerfile -t fhe-dnn-bench/helayers:latest .
ARG BASE_IMAGE=fhe-dnn-bench/base:latest
FROM ${BASE_IMAGE}

ARG PYHELAYERS_VERSION=1.5.5.4
RUN pip install --no-cache-dir "pyhelayers==${PYHELAYERS_VERSION}" "onnx>=1.14" \
    && python -c "import pyhelayers; print('pyhelayers', pyhelayers.VERSION)"

COPY compilers/helayers /bench/compilers/helayers
RUN rm -rf /bench/compilers/helayers/src
