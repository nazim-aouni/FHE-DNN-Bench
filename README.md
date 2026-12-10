# fhe-dnn-bench

A reproducible framework for comparing FHE compilers for deep neural networks
(and, from iteration 2, hand-written expert circuits) on the same benchmarks,
parameters, hardware and metrics.

* **Unified specs, native implementations.** Each benchmark is one YAML spec
  with shared weights and reference outputs; each compiler implements it in
  its own front end (PyTorch, MLIR, ONNX, tensor DSL).
* **Pinned compilers.** Every compiler is a git submodule at a fixed commit,
  built in its own Docker image.
* **Failures are data.** Every configuration writes one JSON `RunRecord`,
  whether it ran, failed to compile, timed out or is unsupported.

## Status (iteration 3)

| Compiler                                                 | Scheme | Front end              | Backend                | Params modes          | Smoke (`tiny_mlp`, `dot_product`)                      |
| -------------------------------------------------------- | ------ | ---------------------- | ---------------------- | --------------------- | ------------------------------------------------------ |
| [Orion](https://github.com/baahl-nyu/orion)              | CKKS   | PyTorch                | Lattigo                | fixed                 | pass (P-small)                                         |
| [HEIR](https://github.com/google/heir)                   | CKKS   | linalg MLIR            | Lattigo (generated Go) | auto, fixed           | pass (auto, P-small)                                   |
| [ANT-ACE](https://github.com/ant-research/ace-compiler)  | CKKS   | ONNX                   | ANT runtime (C)        | auto, fixed (partial) | pass (auto, P-small, P-boot-A); auto picks insecure N  |
| [Fhelipe](https://github.com/fhelipe-compiler/fhelipe)   | CKKS   | tensor DSL             | Lattigo (C++ wrapper)  | auto, fixed (partial) | pass (P-small); auto ran out of memory on an 8 GB host |
| [HElayers](https://ibm.github.io/helayers/)              | CKKS   | ONNX                   | SEAL, OpenFHE, Lattigo | auto, fixed           | pass (auto, all three backends); P-small infeasible    |
| [EVA](https://github.com/microsoft/EVA)                  | CKKS   | Python vector programs | SEAL 3.6               | auto                  | pass (auto)                                            |
| [Hecate / DaCapo](https://github.com/corelab-src/dacapo) | CKKS   | Python tracing → MLIR  | SEAL HEVM              | auto                  | pass (auto, ELASM); DaCapo bootstrapping needs HEaaN   |
| [Concrete ML](https://github.com/zama-ai/concrete-ml)    | TFHE   | PyTorch (quantized)    | Concrete               | auto                  | pass (auto, 5-bit); separate TFHE track                |

All of these were checked on real encrypted runs with native builds; the
Docker images themselves have not been built yet. See
[`docs/VALIDATION.md`](docs/VALIDATION.md) for the build details, numbers and
the issues found along the way.

**Iteration 3: all 28 benchmarks are implemented** for every compiler whose
front end can express them (HEIR and Concrete ML 27, Fhelipe 25, Orion 22,
HElayers 20, ANT-ACE 19, EVA 10, Hecate 9). One shared model definition
(`utils/models/`) is translated into each front end. Weights, inputs and reference
outputs are deterministic. The network implementations were checked in plaintext
only; their first encrypted runs are the HPC sweep. The matrix, the reasons for
every unsupported pair and the checks are in
[`docs/BENCHMARK_IMPLEMENTATIONS.md`](docs/BENCHMARK_IMPLEMENTATIONS.md).

Iteration 1 added Orion, HEIR, ANT-ACE and Fhelipe (Fhelipe because it
targets Lattigo, like Orion and HEIR, which allows same-backend comparisons).
Iteration 2 added four DNN-oriented compilers: HElayers (one front end over
three backends), EVA and Hecate (SEAL-based scale management, the line of work
DaCapo extends) and Concrete ML, the first TFHE compiler, which forms its own
track (DESIGN A6). Pinned commits, licenses, deferred and excluded candidates
are in [`compilers/registry.yaml`](compilers/registry.yaml).

## Quick start

```bash
# 1. Clone with the pinned compilers (Fhelipe's nested submodule uses an SSH URL)
git config --global url."https://github.com/".insteadOf "git@github.com:"
git clone --recurse-submodules <this-repo> fhe-dnn-bench && cd fhe-dnn-bench
#    or, in an existing checkout:  git submodule update --init --recursive

# 2. Install the harness and run the unit tests
pip install -e ".[dev,analysis]"
pytest && ruff check .

# 3. Build the images (from the repository root)
docker build -f docker/base/Dockerfile -t fhe-dnn-bench/base:latest .
docker build -f compilers/orion/Dockerfile -t fhe-dnn-bench/orion:latest .   # same for every compiler

# 4. Smoke test, then measure
python scripts/smoke_test.py --docker
python scripts/run_compiler.py --compiler orion --bench tiny_mlp --params fixed:P-small --threads 1,N
python scripts/run_all.py --sweep configs/sweeps/pilot.yaml      # runs aggregate.py at the end
```

Per-op reference costs (for the normalized cost) and security estimates:

```bash
docker run --rm -v "$PWD:/bench" --entrypoint python fhe-dnn-bench/orion:latest \
    scripts/microbench.py --profile P-small --profile P-boot-A
docker build -f docker/security/Dockerfile -t fhe-dnn-bench/security:latest .
docker run --rm -v "$PWD:/bench" fhe-dnn-bench/security:latest
```

Every script has `--help`. Runs are resumable: a configuration with an
existing record is skipped unless `--force` is given. Timed jobs always run one
at a time; run full sweeps on a dedicated node, not on hosted CI runners.

## Layout

```
compilers/            registry.yaml + one folder per compiler:
  <name>/src/           upstream submodule (untouched)
  <name>/Dockerfile     builds src at the pinned commit on top of docker/base
  <name>/driver.py      implements utils/driver_base.py
  <name>/support.yaml   per benchmark: supported | partial | planned | unsupported + reason
  <name>/benchmarks/    native implementations, by category, plus <name>_graph.py,
                        the translator from the shared model graph
benchmarks/           YAML specs only (smoke, general_ml, cnn, rnn, transformer, kernels)
configs/params/       shared CKKS profiles: P-small, P-boot-A, P-boot-B
configs/sweeps/       smoke, pilot, base-{light,cnn,seq}, full
utils/                the `fhe_dnn_bench` package: harness, drivers base, orchestration
utils/models/         shared model graphs: zoo, weights, reference, rewrites, ONNX, vector lowering
utils/metrics/        metric implementations; formulas in METRICS.md
scripts/              run_compiler, run_all, aggregate, smoke_test, microbench,
                      harvest_benchmarks, estimate_security, bump_pin
results/raw/          <compiler>/<run_id>.json per configuration, and <compiler>/results.jsonl
                      growing as runs finish (not committed)
results/aggregated/   runs.parquet, summary.csv, support_matrix.csv, plots/
docker/               base image and the security (SageMath) image
.github/workflows/    lint-test (push/PR); docker-ci and upstream-check (manual only)
```

## Method in brief

* **Two tracks.** `fixed-model`: every compiler evaluates the spec's exact
  network and activation polynomial. `open`: each compiler may use its own
  approximation but must meet the spec's accuracy threshold.
* **Two parameter modes.** `auto`: the compiler chooses, the harness records
  what it chose and estimates its security. `fixed:<profile>`: the shared
  profile is imposed; compilers that cannot accept it return `unsupported`.
* **Native and normalized cost.** Latency is reported on each compiler's own
  backend, plus Σ op count × per-op cost on one reference library (Lattigo).
* **Status values.** `ok | compile_fail | run_fail | timeout | oom | wrong_output | unsupported`.

Design decisions are frozen in [`DESIGN.md`](DESIGN.md); metric formulas are in
[`utils/metrics/METRICS.md`](utils/metrics/METRICS.md); adding a compiler is
described in [`docs/ADDING_A_COMPILER.md`](docs/ADDING_A_COMPILER.md); all commands, and
how to run on the Jubail HPC cluster, are in [`docs/RUNNING.md`](docs/RUNNING.md).

## Reported vs reproduced

Numbers that could not be reproduced go in [`results/reported.yaml`](results/reported.yaml),
labelled "reported, not reproduced", with their source. They are never mixed
with measured records.

## Licensing

This framework is MIT-licensed. Submodules keep their upstream licenses
(Orion: MIT; HEIR: Apache-2.0; ANT-ACE: Apache-2.0 WITH LLVM-exception;
Fhelipe: GPL-3.0; EVA: MIT; Hecate / DaCapo: MIT; Concrete ML:
BSD-3-Clause-Clear, and Zama states that commercial use needs a separate
patent license). HElayers is a binary-only community edition for
non-commercial use without redistribution: its image is built locally and
never pushed (`docker-ci.yml` skips the push), and no pin bumps are automated.
Check redistribution terms, in particular for GPL-3.0 components, before
publishing built images.
