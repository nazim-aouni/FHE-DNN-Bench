# Adding a compiler

1. **Check inclusion criteria**: public code, builds in a pinned container,
   compiles at least the smoke benchmark, exposes latency and op counts. If it
   fails any of these, add it under `deferred:` in `compilers/registry.yaml`
   with the reason instead.
2. **Pin it**: for a binary-only distribution (e.g. HElayers), pin the
   package version and its documentation repository instead, and exclude it
   from `upstream-check.yml`. Otherwise verify the URL with `git ls-remote`, then
   `git submodule add <url> compilers/<name>/src` and check out the commit to pin.
   Add an entry to `compilers/registry.yaml` (all fields are validated by
   `utils/registry.py`). `<name>` is lowercase with underscores.
3. **Dockerfile**: `compilers/<name>/Dockerfile`, `FROM ${BASE_IMAGE}`
   (`docker/base`), build `src` at the pinned commit, then copy
   `compilers/<name>` (without `src`) to `/bench/compilers/<name>`.
4. **Driver**: `compilers/<name>/driver.py` defines `class Driver(DriverBase)`
   with `name = "<name>"` and implements `capabilities()`, `compile()` and
   `run()` (see `utils/driver_base.py`). Return raw observations only; the
   harness computes metrics. Raise `UnsupportedError` for anything the
   compiler cannot express, never fail silently. Record the parameters the
   compiler actually used in `Artifact.params` (or `metadata["reported_params"]`
   if it only exposes part of them). Declare the schemes it runs in
   `Capabilities.schemes`; a non-CKKS scheme also needs a threshold in the
   specs' `min_precision_bits_by_scheme`. Compiler-specific knobs that are not
   benchmark variants (quantization bits, scale-management pass) are read from
   `FHE_BENCH_<NAME>_*` environment variables, documented in the driver, and
   echoed into `Artifact.metadata` so they appear in the record.
   If the runtime generates its own keys, report their size in `RawRun.key_bytes`.
5. **Benchmarks**: implement `smoke/tiny_mlp` first, in the compiler's native
   front end, loading weights with `fhe_dnn_bench.weights.load_weights(spec)`.
   Reuse upstream examples where they exist and cite them in `support.yaml`.
6. **support.yaml**: one entry per benchmark you have looked at:
   `supported | partial | planned | unsupported`, with a reason.
7. **Check**: `pytest` (driver loading and support-matrix tests run for every
   registry entry), then build the image and run
   `python scripts/smoke_test.py --docker --compiler <name>`.
8. Add the compiler to the matrix in `.github/workflows/docker-ci.yml` and
   `upstream-check.yml`, and to `configs/sweeps/*.yaml`.
