# Orbit (USENIX Security'26) with its pinned Lattigo runtime and the patched DaCapo front end.
# Not built in CI yet (manual workflow only); the native path is Slurm scripts/setup_orbit.sh.
FROM ubuntu:24.04
ARG ORBIT_COMMIT=ec4c2a3ef98ef2f6811772c3834f3f27e1b2c6ad
ARG LATTIGO_COMMIT=5dbffbdea05394de2ca3a432ed5318aa832e3f40
ARG DACAPO_COMMIT=4616402710f39df3e5f5bd7930a6c036025aaac3
RUN apt-get update && apt-get install -y --no-install-recommends \
      git ca-certificates python3 python3-venv python3-dev build-essential cmake ninja-build \
      clang-18 llvm-18-dev libmlir-18-dev mlir-18-tools golang-go time && \
    rm -rf /var/lib/apt/lists/*
RUN git clone https://github.com/cmu-cryptosystems/Orbit.git /opt/orbit && \
    git -C /opt/orbit checkout $ORBIT_COMMIT && \
    git clone https://github.com/tuneinsight/lattigo.git /opt/orbit/backend/lattigo && \
    git -C /opt/orbit/backend/lattigo checkout $LATTIGO_COMMIT && \
    git clone https://github.com/corelab-src/dacapo.git /opt/orbit/frontend/dacapo && \
    git -C /opt/orbit/frontend/dacapo checkout $DACAPO_COMMIT && \
    git clone --depth 1 --branch 4.0.0 https://github.com/microsoft/SEAL.git /opt/seal-src
RUN cmake -S /opt/seal-src -B /opt/seal-src/build -DCMAKE_INSTALL_PREFIX=/opt/seal40 && \
    cmake --build /opt/seal-src/build -j && cmake --install /opt/seal-src/build
RUN cd /opt/orbit/frontend && ./patch_dacapo.sh && cd dacapo && \
    cmake -G Ninja -S . -B build -DCMAKE_C_COMPILER=clang-18 -DCMAKE_CXX_COMPILER=clang++-18 \
      -DMLIR_DIR=/usr/lib/llvm-18/lib/cmake/mlir -DLLVM_DIR=/usr/lib/llvm-18/lib/cmake/llvm \
      -DCMAKE_PREFIX_PATH=/opt/seal40 && ninja -C build
RUN cd /opt/orbit/backend && ./patch_lattigo.sh && cd lattigo && go mod tidy && \
    cd lowering && go build -o fhe_binary ./fhe
RUN python3 -m venv /opt/venv && /opt/venv/bin/pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu && \
    /opt/venv/bin/pip install --no-cache-dir gurobipy networkx joblib matplotlib more-itertools einops && \
    /opt/venv/bin/pip install --no-cache-dir /opt/orbit/frontend/dacapo/python/hecate /opt/orbit/frontend/dacapo/python/poly
ENV ORBIT_ROOT=/opt/orbit HECATE=/opt/orbit/frontend/dacapo PATH=/opt/venv/bin:$PATH
