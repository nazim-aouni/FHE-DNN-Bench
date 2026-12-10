# SageMath + lattice-estimator, for re-estimating the security of every run.
# Build from the repository root:
#   docker build -f docker/security/Dockerfile -t fhe-dnn-bench/security:latest .
# Pin SAGE_IMAGE to a specific tag for reproducible estimates.
ARG SAGE_IMAGE=sagemath/sagemath:latest
FROM ${SAGE_IMAGE}

ARG ESTIMATOR_COMMIT=67e4e7d7f658b572128c22698a0fb6226e1e8358
USER root
RUN git clone https://github.com/malb/lattice-estimator /opt/lattice-estimator \
    && git -C /opt/lattice-estimator checkout ${ESTIMATOR_COMMIT}
ENV PYTHONPATH=/opt/lattice-estimator

WORKDIR /bench
COPY pyproject.toml README.md LICENSE ./
COPY utils ./utils
RUN sage -pip install --no-cache-dir -e .
COPY configs ./configs
COPY scripts ./scripts

ENTRYPOINT ["sage", "-python", "scripts/estimate_security.py"]
