# FHE-DNN-Bench

FHE-DNN-Bench is a research framework for comparing compiler systems for
deep-neural-network inference with fully homomorphic encryption (FHE). It gives
each compiler the same benchmark specifications and records comparable run
metadata, outcomes, and metrics.

## What is in this repository

- **Benchmark suite:** 28 shared specifications covering smoke tests, general
  machine learning, CNNs, RNNs, transformers, and FHE kernels, plus the 13
  configurations of Orion's DNN suite.
- **Compiler integrations:** adapters and benchmark translators for Orion,
  HEIR, ANT-ACE, Orbit, Fhelipe, Concrete ML, HElayers, EVA, and Hecate/DaCapo.
  `compilers/registry.yaml` records pinned revisions, licenses, capabilities,
  and candidates that are not integrated.
- **Shared evaluation harness:** specification parsing, orchestration, run
  records, metric calculation, support reporting, and optional security
  estimation.
- **Experiments and infrastructure:** Docker definitions, CI workflows,
  parameter profiles, sweep configurations, tests, and Slurm scripts for
  cluster runs.

Compiler support is benchmark-specific; consult each compiler's `support.yaml` and
[`docs/BENCHMARK_IMPLEMENTATIONS.md`](docs/BENCHMARK_IMPLEMENTATIONS.md) before
choosing a run.

## Orion DNN suite

The Orion suite contains 13 benchmark configurations: MLP, LoLa, and LeNet-5
on MNIST; AlexNet, ResNet-20, and VGG-16 on CIFAR-10 with ReLU and SiLU
variants; MobileNet and ResNet-18 on Tiny ImageNet; and ResNet-34 and ResNet-50
on ImageNet.

Current implementation status in the per-compiler `support.yaml` files:

| Compiler | Supported | Partial | Unsupported |
| --- | ---: | ---: | ---: |
| Orion | 13 | 0 | 0 |
| ANT-ACE | 10 | 1 | 2 |
| Fhelipe | 11 | 2 | 0 |
| Orbit | 6 | 1 | 6 |

Each `support.yaml` gives the reason for every partial or unsupported
configuration.

The trained Orion weights and their training metadata are stored under
`data/weights/`; generated model, input, and reference caches are kept under
`data/models/`. The benchmark specifications themselves are in
[`benchmarks/orion_table2/`](benchmarks/orion_table2/). These large, generated
data assets are gitignored and are not included in a GitHub clone.

## Current validation status

Encrypted end-to-end smoke runs are documented for eight compiler integrations
(Orion, HEIR, ANT-ACE, Fhelipe, HElayers, EVA, Hecate/DaCapo, and Concrete ML)
in [`docs/VALIDATION.md`](docs/VALIDATION.md). Orbit was integrated later, for the
Orion DNN suite, and is not part of that smoke validation. The broader network and kernel
translations have plaintext validation, but should not be treated as encrypted
benchmark results. See
[`docs/BENCHMARK_IMPLEMENTATIONS.md`](docs/BENCHMARK_IMPLEMENTATIONS.md) for
the current support matrix, validation checks, and known limitations.

## Metrics tracked

| Area | Metrics recorded |
| --- | --- |
| Compile and evaluation time | Compile duration (`compile_s`); encrypted latency per sample (`latency_s`: median, IQR, quartiles, min/max, run count, and confidence interval); amortized latency (`amortized_s`) and batch size (`samples_per_batch`); client key-generation, encryption, and decryption times (`client.keygen_s`, `client.encrypt_s`, `client.decrypt_s`) when measurable. |
| Memory and ciphertext size | Peak RAM (`peak_ram_mib`), pre-encoded plaintext weights (`plaintext_weights_mib`), and ciphertext input/output sizes (`client.ct_in_bytes`, `client.ct_out_bytes`). |
| FHE operations and keys | Counts of rotations, ciphertext-ciphertext and plaintext-ciphertext multiplies, scalar multiplies, additions, rescaling, relinearization, key switches, modulus drops, bootstraps, and programmable bootstraps; static/per-layer counts, count source, and cross-checks when available; levels consumed (`levels_consumed`), rotation-key count (`rot_keys`), and evaluation-key memory (`key_mib`). |
| Output quality | Absolute, relative, and mean precision in bits (`precision_bits`, `rel_precision_bits`, `mean_precision_bits`); maximum and mean absolute error; argmax agreement; accuracy change in percentage points when labels are available; evaluated sample count; and threshold result (`passed`). |
| Normalized cost | Estimated cost from operation counts and reference timings (`normalized_cost_s`); reference, missing operations, and any partial lower bound. |
| Parameters and security | Actual ring degree, modulus sizes, levels, scales, and other compiler-reported parameters; estimated security bits, method, and verdict. |
| Run outcome and context | Compile and run statuses (`ok`, `compile_fail`, `run_fail`, `timeout`, `oom`, `wrong_output`, or `unsupported`); benchmark, variant, compiler/backend, hardware, and thread metadata. |

See [`utils/metrics/METRICS.md`](utils/metrics/METRICS.md) for field definitions,
formulas, and measurement caveats.

## Quick start

The harness requires Python 3.10 or newer on Linux or macOS. It relies on
POSIX-only process and resource APIs, so on Windows use WSL. To install its
development and analysis dependencies and run the test suite:

```bash
git clone --recurse-submodules https://github.com/nazim-aouni/FHE-DNN-Bench.git fhe-dnn-bench
cd fhe-dnn-bench
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev,analysis]"
python -m pytest
ruff check .
```

Compiler builds and full evaluations have additional compiler-specific
dependencies. Start with the [running guide](docs/RUNNING.md), inspect the
compiler registry and sweep configurations, and use each script's `--help`
before launching a run.

### Compiler source checkout

The Git submodules are initialized by `--recurse-submodules`. ANT-ACE, Fhelipe,
and Orbit are not submodules. Clone them from upstream at the pinned commits with:

```bash
bash "Slurm scripts/fetch_compilers.sh"            # or: ... fetch_compilers.sh orbit
```

This needs access to github.com and places each compiler in
`compilers/<name>/src`. The pinned revisions are listed in
[`compilers/COMPILERS_MANIFEST.txt`](compilers/COMPILERS_MANIFEST.txt). If you have
the split source archives (`compilers/<name>/src-archive/*.part*`, not in Git
because of their size), `bash compilers/unpack_sources.sh` unpacks them instead.

## Repository map

| Path | Contents |
| --- | --- |
| `benchmarks/` | Shared benchmark specifications |
| `configs/` | Parameter profiles and experiment sweeps |
| `compilers/` | Compiler adapters and support declarations |
| `data/` | Local/generated datasets, model weights, and caches; not committed |
| `docker/` | Base and security-estimation container definitions |
| `docs/` | Running, validation, compiler integration, and benchmark documentation |
| `scripts/` | Harness commands for running, aggregating, and analyzing experiments |
| `tests/` | Harness and integration tests |
| `utils/` | Python harness package, models, and metrics |
| `Slurm scripts/`, `scripts/hpc/` | Cluster job and setup scripts, written for NYU Abu Dhabi's Jubail cluster; adapt partitions, reservations, and memory limits for other clusters |
| `results/` | Local run records and generated summaries; most outputs are ignored by Git |

## Citing

If you use FHE-DNN-Bench, please cite it using the metadata in
[`CITATION.cff`](CITATION.cff). GitHub also offers it as "Cite this repository".

## License

FHE-DNN-Bench is released under the [MIT License](LICENSE). The compilers it
integrates keep their own licenses, which are recorded in
[`compilers/registry.yaml`](compilers/registry.yaml).
