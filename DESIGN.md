# Design decisions (frozen; A6 widened in iteration 2)

Changes to this file need a note in the changelog of the survey, because they
change what results mean.

| #   | Decision                        | How it is implemented                                                                                                                                                                                                                                                                          |
| --- | ------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| A1  | Unified spec, not unified IR    | `benchmarks/<category>/<id>.yaml` holds architecture, shared weights (sha256) and reference outputs. Each compiler has a native implementation under `compilers/<name>/benchmarks/`; nothing is translated through a common IR.                                                                |
| A2  | Frozen activation approximation | Records carry `track: fixed-model \| open`. Specs state the fixed-model activation (`activation.approximation`, degrees, coefficients).                                                                                                                                                        |
| A3  | Pin, don't track                | Submodules at the commits in `compilers/registry.yaml`, one Docker image each. `upstream-check.yml` (manual) rebuilds at upstream HEAD, reruns the smoke test and opens a pin-bump PR.                                                                                                         |
| A4  | Native + normalized cost        | Records keep native latency and op counts; `normalized_cost_s` uses per-op costs measured on Lattigo (`scripts/microbench.py`). Same-backend runs: Orion, HEIR, Fhelipe and HElayers target Lattigo; EVA, HElayers and Hecate target SEAL.                                                     |
| A5  | Two parameter modes             | `auto` (compiler-chosen; recorded and security-checked) and `fixed:<profile>` (`configs/params/`). A compiler that cannot take fixed parameters returns `unsupported`.                                                                                                                         |
| A6  | Scheme scope                    | CKKS is the main track. Specs list the schemes they admit (`schemes`); every record carries `scheme`, and pass thresholds may differ per scheme (`min_precision_bits_by_scheme`). TFHE runs (Concrete ML) form a separate track: aggregated and plotted per scheme, never ranked against CKKS. |
| A7  | Hardware                        | One CPU node; `--threads 1,N`; threads pinned with `taskset` / `--cpuset-cpus`; governor, turbo and SMT recorded in every record. GPU backends are a separate track.                                                                                                                           |
| A8  | Batching semantics              | `latency_s` is per sample; `amortized_s = latency / samples_per_batch`. Client-side encode/encrypt is reported separately.                                                                                                                                                                     |
| A9  | Data format                     | One JSON `RunRecord` per configuration (`utils/metrics/schema.py`); `aggregate.py` builds Parquet/CSV and all plots from the records only.                                                                                                                                                     |

## Benchmark variation

One base point plus one-factor-at-a-time sweeps (`BenchSpec.variant_points`),
never a full factorial design.

## Parameter profiles

| Profile  | N    | log QP (residual chain)                          | Use                   |
| -------- | ---- | ------------------------------------------------ | --------------------- |
| P-small  | 2^13 | 218 (HE Standard 128-bit bound, uniform ternary) | leveled smoke / T0–T1 |
| P-boot-A | 2^16 | 638 + bootstrapping primes                       | bootstrapped CNNs     |
| P-boot-B | 2^16 | 497 + bootstrapping primes                       | parameter sensitivity |

Security is estimated per run for the parameters actually used; anything below
128 bits or not verifiable is flagged in the record.
