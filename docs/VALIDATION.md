# Validation log

All eight drivers were exercised end to end on real encrypted inference for
both smoke benchmarks. Records, tables and plots are in
[`docs/validation/`](validation/); they come from a single rerun of every
compiler on 2026-12-09, after the multi-scheme changes of iteration 2.

## Iteration 1: Orion, HEIR, ANT-ACE, Fhelipe

> **These numbers are indicative only.** They come from a 2-vCPU, 8 GB cloud
> VM (Intel Xeon @ 2.1 GHz, Ubuntu 24.04, 1 thread), not the benchmark node,
> and the compilers were built natively, not in the project's Docker images.
> Do not cite them as results.

### How each compiler was built for this check

| Compiler | Build used                                                     | Deviation from the Docker images                                                                                                |
| -------- | -------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------- |
| Orion    | pinned commit, Python 3.12, Go 1.24.7                          | `golang.org/x/*` modules replaced by their GitHub mirrors (the VM blocks the Go module proxy)                                   |
| HEIR     | `heir-opt`/`heir-translate` from the `heir_py` 2026.12.1 wheel | released one day after the pinned commit, not a Bazel build of the pin; same Go mirror replacements (`FHE_BENCH_GO_MOD_APPEND`) |
| ANT-ACE  | native CMake build of the pinned commit (`-j2`)                | none                                                                                                                            |
| Fhelipe  | native SCons build of the pinned commit, Python 3.10           | same Go mirror replacements                                                                                                     |

The Docker images were **not** built here (Docker Hub is unreachable from the
VM). Run `.github/workflows/docker-ci.yml` (manual trigger) to build and
smoke-test them.

### Results (1 thread, 5 timed runs, median)

| Benchmark   | Compiler | Params   | Status  |  Latency | Precision | Rot. keys |       N | Security                         |
| ----------- | -------- | -------- | ------- | -------: | --------: | --------: | ------: | -------------------------------- |
| tiny_mlp    | Orion    | P-small  | ok      |  82.9 ms | 11.7 bits |         7 |    2^13 | unverified (fixed-weight secret) |
| tiny_mlp    | HEIR     | P-small  | ok      |  65.1 ms | 12.1 bits |         5 |    2^13 | secure (HE Standard bound)       |
| tiny_mlp    | ANT-ACE  | P-small  | ok      | 119.9 ms | 11.2 bits |         8 |    2^13 | unverified (P chain hidden)      |
| tiny_mlp    | Fhelipe  | P-small  | ok      | 6432 ms* | 14.4 bits |         – |    2^13 | unverified (chain hidden)        |
| tiny_mlp    | HEIR     | auto     | ok      | 104.8 ms | 23.9 bits |         5 |    2^14 | secure                           |
| tiny_mlp    | ANT-ACE  | auto     | ok      |   1.4 ms | 25.8 bits |         8 | **2^7** | **insecure**                     |
| tiny_mlp    | Fhelipe  | auto     | **oom** |        – |         – |         – |    2^16 | –                                |
| tiny_mlp    | ANT-ACE  | P-boot-A | ok      |  1152 ms | 17.5 bits |         8 |    2^16 | unverified                       |
| dot_product | Orion    | P-small  | ok      |   9.7 ms | 14.7 bits |         5 |    2^13 | unverified                       |
| dot_product | HEIR     | P-small  | ok      |  13.8 ms | 22.6 bits |         3 |    2^13 | secure                           |
| dot_product | ANT-ACE  | P-small  | ok      |  18.8 ms | 13.5 bits |         4 |    2^13 | unverified                       |
| dot_product | Fhelipe  | P-small  | ok      | 1825 ms* | 18.9 bits |         – |    2^13 | unverified                       |
| dot_product | HEIR     | auto     | ok      |  26.0 ms | 23.3 bits |         3 |    2^14 | secure                           |
| dot_product | ANT-ACE  | auto     | ok      |   0.1 ms | 25.2 bits |         4 | **2^5** | **insecure**                     |
| dot_product | ANT-ACE  | P-boot-A | ok      | 162.1 ms | 21.0 bits |         4 |    2^16 | unverified                       |

\* Fhelipe's evaluation runs as a separate process, so its latency includes
loading keys and ciphertexts from disk (and one bootstrapping it inserted for
`tiny_mlp`). It is not comparable with the in-process latencies of the others
until the driver reads Fhelipe's internal timers.

Orion does not select parameters, so it has no `auto` rows (`unsupported` by
design). "unverified" rows need the lattice-estimator (`docker/security`).

### Issues found and fixed during validation

1. **HEIR front end**: `heir-opt` rejected a `1×N` `linalg.matmul` against a
   constant (rewritten to `vecmat` with mismatched ranks). Smoke models now use
   1-D `linalg.matvec`, as in HEIR's own `matvec_512x784` example.
2. **HEIR parsing**: lowered IR aliases types (`!pt`, `!ct`) and carries
   parameters in `paramsLiteral`; the op-count and parameter parsers handle both.
3. **Prime generation**: primes could land just above 2^bits, giving log QP =
   220 > 218 for P-small (below 128-bit security). The security check caught
   it; primes now stay strictly below 2^bits.
4. **Orion microbenchmark**: Orion's `RescaleNew` rescales its input in place,
   so repeats after the first measured a no-op. Each repeat now rescales a
   fresh product.
5. **ANT-ACE**: the C runtime is a CMake ExternalProject (benchmarks are built
   in `release/rtlib/build`); the CKKS options at this commit are
   `poly_deg/hw/q0/sf` (the upstream scripts' `sk_hw` is stale); the upstream
   build script's unbounded `-j` ran out of memory.
6. **ANT-ACE auto mode chooses insecure parameters** (N = 32 and N = 128):
   without a fixed ring degree it sizes N from the message length only. These
   runs are now flagged `insecure` and excluded from comparison plots.
7. **Fhelipe**: `--avoid_writes` (used by upstream's simulator flow) skips
   `enc.cfg`, which the runtime needs; the frontend pins `torch~=1.13`, so the
   image uses Python 3.10; `io_utils.h` lacks `#include <unordered_map>` for
   newer libstdc++ (force-included in the image); auto mode (N = 2^16 with
   bootstrapping keys) exceeds the 8 GB VM.
8. **Reporting**: comparison plots are now one per parameter profile and omit
   runs proven insecure; normalized cost lists ops without a measured cost
   (Orion's linear transforms run inside Go and are not costed yet).

## Iteration 2: HElayers, EVA, Hecate / DaCapo, Concrete ML (2026-12-09)

The iteration-1 compilers were rerun with the same commands after the
multi-scheme changes (`schemes`, per-scheme thresholds, `scheme` in every
record). Every status matched the table above; latencies moved by up to about
20 % (shared VM) and precision by under 1 bit. The records in
`docs/validation/` are from this rerun.

### How each compiler was built

| Compiler        | Build used                                                                                   | Deviation from the Docker images                                          |
| --------------- | -------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------- |
| HElayers        | `pyhelayers` community wheel, Python 3.12                                                    | none (binary-only; the image is never pushed)                             |
| EVA             | native CMake build of the pinned commit on SEAL 3.6.4, Python 3.10                           | none; GCC 13 needs `-include mutex` / `-include cstdint`, as in the image |
| Hecate / DaCapo | native Ninja build of the pinned commit, clang-18, MLIR 18.1.3 (Ubuntu packages), SEAL 4.0.0 | none                                                                      |
| Concrete ML     | `concrete-ml==1.9.0` wheel (tag of the pinned commit), Python 3.12                           | none                                                                      |

### Results (1 thread, 5 timed runs, median; all `auto` unless stated)

| Benchmark   | Compiler                     | Scheme | Backend   | Status       | Latency | Precision | Rot. keys |    N | Security                    |
| ----------- | ---------------------------- | ------ | --------- | ------------ | ------: | --------: | --------: | ---: | --------------------------- |
| tiny_mlp    | HElayers                     | CKKS   | SEAL      | ok           | 15.5 ms | 21.1 bits |         5 | 2^13 | unverified (P chain hidden) |
| tiny_mlp    | HElayers                     | CKKS   | OpenFHE   | ok           | 35.6 ms | 23.4 bits |         5 | 2^13 | unverified                  |
| tiny_mlp    | HElayers                     | CKKS   | Lattigo   | ok           | 91.6 ms | 19.4 bits |         5 | 2^15 | unverified                  |
| tiny_mlp    | HElayers (P-small)           | CKKS   | SEAL      | compile_fail |       – |         – |         – |    – | infeasible for HElayers     |
| tiny_mlp    | EVA                          | CKKS   | SEAL 3.6  | ok           |  234 ms | 20.2 bits |        15 | 2^14 | secure                      |
| tiny_mlp    | Hecate (ELASM, waterline 40) | CKKS   | SEAL HEVM | ok           |  635 ms | 27.9 bits |        15 | 2^15 | secure                      |
| tiny_mlp    | Concrete ML (5-bit)          | TFHE   | Concrete  | ok           |  699 ms |  5.1 bits |         – |    – | compiler-declared 128-bit   |
| dot_product | HElayers                     | CKKS   | SEAL      | ok           |  2.1 ms | 25.2 bits |         1 | 2^13 | unverified                  |
| dot_product | HElayers (P-small)           | CKKS   | SEAL      | compile_fail |       – |         – |         – |    – | infeasible for HElayers     |
| dot_product | EVA                          | CKKS   | SEAL 3.6  | ok           |  5.7 ms | 29.5 bits |         3 | 2^13 | secure                      |
| dot_product | Hecate (ELASM, waterline 40) | CKKS   | SEAL HEVM | ok           | 30.9 ms | 26.5 bits |         3 | 2^15 | secure                      |
| dot_product | Concrete ML (5-bit)          | TFHE   | Concrete  | ok           |  1.7 ms |  5.6 bits |         – |    – | compiler-declared 128-bit   |

Concrete ML is judged against the TFHE threshold (4 bits) and plotted on its
own (`latency_native_tfhe_auto.png`); it has no normalized cost, because the
reference per-op costs are CKKS costs. Its `tiny_mlp` circuit uses 8 PBS and
340 MiB of keys.

Hecate's numbers include costs the others avoid: the public runtime always uses
N = 2^15 with a 13-level chain and generates SEAL's default 28 power-of-two
Galois keys (2.6 GB, about 14 s of key generation), so `key_mib` is large and
arbitrary rotations are composed from those keys. ELASM's search makes
`tiny_mlp` compile in about 50 s.

### Issues found and fixed

1. **Scheme-blind thresholds**: Concrete ML first came out `wrong_output`
   against the 10-bit CKKS threshold. Specs now list `schemes` and may set
   `min_precision_bits_by_scheme`; records carry `scheme`; plots are split per
   scheme; normalized cost is computed for CKKS only.
2. **Concrete ML memory**: 6-bit quantization with 8-bit rounding peaked at
   about 6.2 GB; 5 bits (5.1 bits of precision, 1.3 GB) is the default
   (`FHE_BENCH_CML_NBITS` overrides it).
3. **HElayers plaintext model**: `encode_encrypt` fails for a model with
   plaintext weights; the driver uses `encode`. Plaintext weights were about
   6x faster than HElayers' default encrypted model, so the default changed to
   match the other compilers (server-side weights in the clear).
4. **HElayers on P-small**: no configuration fits N = 2^13 with log QP = 218;
   kept as a `compile_fail` finding. `get_modulus_chain` is not implemented
   for Lattigo, so its chain is reported partially.
5. **EVA build**: SEAL 3.6.4 and EVA predate GCC 13 (`unique_lock`,
   `uint32_t`); the image force-includes `<mutex>` and `<cstdint>`. EVA's
   pinned pybind11 needs Python 3.10.
6. **DaCapo bootstrapping is not real on SEAL**: the SEAL HEVM's `bootstrap`
   asserts in debug builds and otherwise decrypts and re-encrypts with the
   secret key. The SEAL latency profile has no bootstrap cost, so `--dacapo`
   inserts a bootstrap even into `tiny_mlp`. The driver refuses any program
   containing bootstrapping (`unsupported`); the default pass is ELASM
   (`FHE_BENCH_HECATE_PASS=elasm|pars|eva|dacapo`). DaCapo itself needs the
   proprietary HEaaN runtime.
7. **Key memory**: when a runtime reports the size of the keys it generated
   (`RawRun.key_bytes`), that measured size now takes precedence over the
   formula; `rot_keys` stays the number of rotation offsets the program needs.
8. **Excluded**: Intel's he-transformer (archived, tied to the discontinued
   nGraph) is listed under `excluded` in the registry.

## Iteration 3: all benchmarks implemented (2026-12-10)

All 26 network and kernel specs were implemented from one shared model definition, with a
translator per compiler. No compiler source was changed. Nothing was compiled or run
under encryption in this iteration. The checks were plaintext comparisons with the shared
reference, plus parsing and import checks. Results are in
[`BENCHMARK_IMPLEMENTATIONS.md`](BENCHMARK_IMPLEMENTATIONS.md), section 5.

Issues found and fixed while checking:

* **Softmax with masks** (Llama): shifting by the input bound made row sums tiny, so
  Newton reached its iteration cap. The shift is now an upper bound of the row maximum,
  and the exponent is chosen from the observed span.
* **ONNX selection matrices** for the RNN would take 2.6 GB. The exporter now refuses
  them, and the RNN is unsupported for ANT-ACE and HElayers.
* **Constants and output names.**
  * ANT-ACE has no Identity operator, so the output producer is renamed instead.
  * HElayers constants are scalars where possible (MobileNet-v2: 610 MB → 9.3 MB).
* **Orion:** the helper attribute `half` shadowed `nn.Module.half()`; it was renamed.
* **HEIR:**
  * pad constants are defined outside the `tensor.pad` region;
  * Swin's 3-D window tensors no longer receive a batch dimension.
* **Fhelipe:** unpadded average pools (AlexNet's adaptive pool) are now sums of shifts,
  because `avg_pool2d` zeroes border taps.

## Open items

* Build and smoke-test all images with `docker-ci.yml`; run `docker/security`
  (HElayers, Orion, ANT-ACE and Fhelipe rows are still `unverified`).
* Fhelipe: in-process eval timing and rotation-key count from `rt.df`.
* ANT-ACE: expose the P chain (key memory, full security estimate).
* Hecate: DaCapo bootstrapping only if a HEaaN runtime becomes available.
* Concrete ML: quantization-aware training for the CNN specs (post-training
  quantization only so far), still on its own track.
* Run `configs/sweeps/pilot.yaml` and the `base-*` sweeps on Jubail: the first
  encrypted runs of the network implementations.
* Add the hand-written baseline FHE-MP-CNN (already reachable; see `deferred`).
