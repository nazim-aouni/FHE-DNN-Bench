# Metric definitions

Every run produces one `RunRecord` (`schema.py`). This file defines each field
and how it is computed. Unit tests in `tests/metrics/` check every formula.

## Timing (`timing.py`)

| Field | Definition |
|-------|------------|
| `compile_s` | Wall time of the whole compile step (front end + code generation + native build, if any). Per-stage times are kept in `extra.artifact`. A **feasibility gate**, not a ranking metric: runs over `--timeout` (default 3600 s; `timeout_s: null` in a sweep, or `--timeout 0`, means no limit) are recorded as `timeout`. There is no memory gate by default: a compile that succeeds is feasible on the node, and a process killed for lack of memory is recorded as `oom`. |
| `latency_s` | Server-side encrypted evaluation time **per sample**. Each timed run evaluates every benchmark input (`inputs_generator.count`, 1–4) and divides by their number. Median, IQR (Q3 − Q1) and a distribution-free confidence interval for the median (`ci_low`, `ci_high`, `ci_coverage`: order statistics, ≥ 95 % from 6 runs, [min, max] at 93.75 % for 5) over ≥ 5 warm runs; cheap configurations get up to 30 (`max_runs`, `min_time_s`; see RUNNING.md section 5). Warm-up runs are discarded. Key generation, encryption and decryption are excluded. |
| `amortized_s` | `latency_s.median / samples_per_batch`. Equals the latency unless a compiler packs several samples per ciphertext. |
| `client.keygen_s`, `encrypt_s`, `decrypt_s` | Median over runs of the client-side phases, per sample. A driver omits a phase it cannot separate (e.g. Orion generates keys during compilation). |

Drivers that time a separate process (Fhelipe) report process wall time, which
includes loading keys and ciphertexts from disk; `extra.artifact.eval_timing`
says so.

## Memory (`memory.py`)

| Field | Definition |
|-------|------------|
| `peak_ram_mib` | Maximum of the per-process peaks: `/usr/bin/time -v` "Maximum resident set size" for subprocess drivers (HEIR, ANT-ACE, Fhelipe), `getrusage(RUSAGE_SELF).ru_maxrss` for in-process drivers (Orion, Concrete ML, HElayers, EVA, Hecate), else cgroup v2 `memory.peak`. In-process peaks also include the Python interpreter, the framework and the model's weights and reference arrays (tens to a few hundred MiB); compare small differences with care. Model generation (calibration) runs in a separate process and is never included. |
| `plaintext_weights_mib` | `#plaintexts × N × #primes × 8 B` for pre-encoded weights, when the driver reports the count. |
| `client.ct_in_bytes`, `ct_out_bytes` | `(degree + 1) × N × #primes(level) × 8 B`. |

## Keys (`keys.py`)

* `rot_keys`: number of distinct non-trivial Galois (rotation) keys. **Compiler-intrinsic**; use it to rank compilers.
* `key_mib`: total evaluation-key memory, **deployment-relevant**:

  key_bytes ≈ Σ_keys 2 · dnum · N · (#primes in QP) · 8 B, with dnum = ⌈|Q| / |P|⌉,

  summed over relinearization, rotation and bootstrapping keys. When a driver
  reports the size of the keys its runtime actually generated (`RawRun.key_bytes`:
  Concrete ML's key sizes, Hecate's serialized SEAL keys), that size is used
  instead. Left empty when neither is available, e.g. the compiler does not
  expose its P chain (ANT-ACE, Fhelipe) or bootstrapping keys cannot be counted
  (see `extra.artifact`).

## Quality (`precision.py`)

* `precision_bits = −log2 ‖y_FHE − y_plain‖∞` over all evaluated samples **of all timed runs** (CKKS noise differs between runs; the worst case is reported), capped at 60 bits.
* `rel_precision_bits = −log2 (‖y_FHE − y_plain‖∞ / ‖y_plain‖∞)`: the same error relative to the output scale, reported alongside. Thresholds stay on absolute precision (the usual CKKS convention), so specs whose outputs are small use higher thresholds: with `‖y‖∞ ≈ 0.04` (HELR), 8 absolute bits would accept a 9 % error, so HELR requires 12. The thresholds were set so that every spec also has at least about 4 relative bits.
* `y_plain` is the shared NumPy reference of the **same** network (fixed-model track: the same polynomial activations), so precision measures the error added by encryption and by the compiler, not the error of approximating ReLU.
* `max_abs_error`, `mean_abs_error`: ∞-norm and mean of |y_FHE − y_plain|.
* `argmax_agreement`: fraction of samples whose arg-max class is unchanged (multi-output only).
* `acc_delta_pp = 100 · (top1_FHE − top1_plain)` against dataset labels, when the reference file has labels.
* `passed`: `precision_bits ≥ pass_criteria.precision_threshold(scheme)` from the spec, i.e.
  `min_precision_bits_by_scheme[scheme]` if set, else `min_precision_bits`; otherwise the
  status is `wrong_output`. The record's `scheme` (`ckks`, `tfhe`) says which threshold applied.
  Quantized TFHE pipelines are bounded by their bit width, so their threshold is lower and
  they are never ranked against CKKS (DESIGN A6).

## Operation counts (`opcounts.py`)

Counted ops: `rot`, `ctct_mul`, `ptct_mul`, `scalar_mul`, `add` (incl. sub), `rescale`,
`relin`, `ks`, `mod_drop`, `bts`, `pbs` (TFHE programmable bootstrapping), plus driver-specific keys (e.g. Orion's
`linear_transform`, `poly_eval`, which run inside the backend). Counts are per sample.

* **Dynamic**: a `CountingProxy` around the backend evaluator object (Orion).
* **Static**: parsing emitted code: HEIR's `lattigo` dialect MLIR, Fhelipe's
  `rt.df` ciphertext program, ANT-ACE's generated C (call sites only; loops are
  not unrolled, so totals are a lower bound and pt×ct products emitted at the
  polynomial level are not visible), EVA's compiled graph (`Program.to_DOT()`),
  Hecate's optimized CKKS-dialect MLIR, HElayers' mockup replay (operation
  counters of a not-secure mockup context running the same model) and Concrete
  ML's circuit statistics (PBS, key switches, additions, scalar products).
* `ops_crosscheck`: when both are available, totals of rot / ctct_mul / ptct_mul /
  rescale / bts are compared and mismatches listed. Disagreement is reported, not resolved.
* `ks`: if not counted directly, `rot + relin` is the implied number of key switches.

## Normalized cost (`normalized.py`)

`normalized_cost_s = Σ_op count(op) × cost(op)`, where `cost(op)` is the median
per-op time measured by `scripts/microbench.py` on the reference library
(default: Lattigo through Orion's bindings) for the same parameter profile, at 1 thread.

* Measured ops: `ctct_mul` (including relinearization, which is therefore costed 0),
  `ptct_mul`, `scalar_mul`, `add`, `rot`, `rescale`, and `bts` for bootstrapping
  profiles. `mod_drop` is costed 0 (it only truncates RNS limbs).
* Every op is timed at the **top level** of the chain, so costs are upper bounds for
  ops run lower in the chain. The bias is the same for every compiler.
* `normalized_cost_s` is reported only when every counted op has a cost. Otherwise it is
  empty, the uncosted ops are listed in `normalized_missing_ops`, and the partial sum
  is kept in `extra.normalized_cost_lower_bound_s`. Orion is the usual case: its linear
  transforms and polynomial evaluations run inside Go and are counted as calls
  (`linear_transform`, `poly_eval`), not as primitives.
* Concrete ML (TFHE) is never normalized against CKKS costs.
* Normalization needs `results/microbench/lattigo/<profile>.json`: run
  `microbench.sbatch` once. `auto` runs use the spec's `default_profile` costs.

## Security (`security.py`)

Security is estimated for the parameters the run **actually** used:

1. lattice-estimator (`LWE.estimate.rough`, ternary or sparse-ternary secret, σ = 3.19), when importable (SageMath; see `docker/security`);
2. otherwise the HE Standard (2018) 128-bit bound on log QP for uniform ternary secrets, N = 2^10 … 2^15;
3. otherwise `unverified`.

`params.sec_flagged` is true for any run below 128 bits **or** not verifiable.
The HE Standard table stops at N = 2^15, so every bootstrapping run (N = 2^16) stays
`unverified` until `scripts/estimate_security.py` is run in the SageMath image.

## Status values (`status.py`)

`ok | compile_fail | run_fail | timeout | oom | wrong_output | unsupported`. A
failure is a result: every configuration writes a record. A job killed by SIGKILL
without writing a record (the kernel's or Slurm's out-of-memory killer) is recorded
as `oom`; any other exit without a record is `run_fail` with the exit code.
