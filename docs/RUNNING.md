# Running fhe-dnn-bench

This guide covers what the framework can run today, the commands to run it, and how to run
the evaluation on the NYU Abu Dhabi **Jubail** HPC cluster. All commands are run from the
repository root.

## 1. Supported compilers

| Compiler        | Registry name | Scheme | Front end              | Backends               | Params modes          | Pinned version                      |
| --------------- | ------------- | ------ | ---------------------- | ---------------------- | --------------------- | ----------------------------------- |
| Orion           | `orion`       | CKKS   | PyTorch                | Lattigo                | fixed                 | commit in `compilers/registry.yaml` |
| HEIR            | `heir`        | CKKS   | linalg MLIR            | Lattigo (generated Go) | auto, fixed           | 〃                                  |
| ANT-ACE         | `ant_ace`     | CKKS   | ONNX                   | ANT runtime (C)        | auto, fixed (partial) | 〃                                  |
| Fhelipe         | `fhelipe`     | CKKS   | tensor DSL             | Lattigo (C++ wrapper)  | auto, fixed (partial) | 〃                                  |
| HElayers        | `helayers`    | CKKS   | ONNX                   | SEAL, OpenFHE, Lattigo | auto, fixed           | `pyhelayers` wheel                  |
| EVA             | `eva`         | CKKS   | Python vector programs | SEAL 3.6.4             | auto                  | 〃                                  |
| Hecate / DaCapo | `hecate`      | CKKS   | Python tracing → MLIR  | SEAL HEVM              | auto                  | 〃                                  |
| Concrete ML     | `concrete_ml` | TFHE   | PyTorch (quantized)    | Concrete               | auto                  | v1.9.0                              |

Concrete ML is a TFHE compiler: its results form a separate track and are never ranked
against the CKKS compilers (DESIGN A6). Results from the last validation run are in
[`VALIDATION.md`](VALIDATION.md).

## 2. Benchmarks

`✓` implemented, `~` partial, `✗` unsupported (with a reason in
`compilers/<name>/support.yaml`). All 28 specs are `ready`: weights, inputs and
reference outputs are generated deterministically from the spec. How each benchmark is
implemented per compiler, and why the `✗` cells are unsupported, is in
[`BENCHMARK_IMPLEMENTATIONS.md`](BENCHMARK_IMPLEMENTATIONS.md).

| Category | Benchmark | orion | heir | ant_ace | fhelipe | concrete_ml | helayers | eva | hecate |
|---|---|---|---|---|---|---|---|---|---|
| smoke | `dot_product` | ✓ | ✓ | ~ | ✓ | ✓ | ✓ | ✓ | ✓ |
| smoke | `tiny_mlp` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| general_ml | `helrm_criteo` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✗ | ✗ |
| general_ml | `logreg_training` | ✗ | ✓ | ✗ | ✓ | ✓ | ✗ | ✗ | ✗ |
| general_ml | `mlp_mnist` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| cnn | `alexnet_cifar10` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✗ | ✗ |
| cnn | `lenet5_mnist` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| cnn | `lola_cifar10` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✗ | ✗ |
| cnn | `lola_mnist` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| cnn | `mobilenet_v1_tinyimagenet` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✗ | ✗ |
| cnn | `mobilenet_v2_fashion_mnist` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✗ | ✗ |
| cnn | `resnet18_cifar10` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✗ | ✗ |
| cnn | `resnet20_cifar10` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✗ | ✗ |
| cnn | `resnet32_cifar100` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✗ | ✗ |
| cnn | `squeezenet_cifar10` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✗ | ✗ |
| cnn | `vgg16_cifar10` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✗ | ✗ |
| cnn | `yolov1_resnet34` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✗ | ✗ |
| rnn | `rnn_imdb` | ✓ | ✓ | ✗ | ✓ | ✓ | ✗ | ✗ | ✗ |
| transformer | `bert_tiny_encoder` | ✗ | ✓ | ✗ | ✓ | ✓ | ✗ | ✗ | ✗ |
| transformer | `llama_block` | ✗ | ✓ | ✗ | ✓ | ✓ | ✗ | ✗ | ✗ |
| transformer | `swin_tiny_cifar10` | ✗ | ✓ | ✗ | ✗ | ✓ | ✗ | ✗ | ✗ |
| transformer | `vit_tiny_mnist` | ✗ | ✓ | ✗ | ✗ | ✓ | ✗ | ✗ | ✗ |
| kernels | `activation_poly` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| kernels | `bootstrap` | ✓ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ |
| kernels | `conv2d` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| kernels | `matmul_ct_ct` | ✗ | ✓ | ✗ | ✓ | ✓ | ✗ | ✓ | ✓ |
| kernels | `matvec_pt_ct` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| kernels | `relu_approx` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✗ |
| | **supported** | 22 | 27 | 19 | 25 | 27 | 20 | 10 | 9 |

> **Only the smoke benchmarks have been measured under encryption so far.** The other
> implementations were checked in plaintext only (see `BENCHMARK_IMPLEMENTATIONS.md`,
> section 5); the first encrypted runs of them will be on Jubail. Unsupported
> configurations still write an `unsupported` record in milliseconds, with the reason.

## 3. Commands

### 3.1 Setup

```bash
git config --global url."https://github.com/".insteadOf "git@github.com:"
git clone --recurse-submodules <this-repo> fhe-dnn-bench && cd fhe-dnn-bench
pip install -e ".[dev,analysis]"
pytest && ruff check .
```

Each compiler runs in its own image. On a machine with Docker:

```bash
docker build -f docker/base/Dockerfile -t fhe-dnn-bench/base:latest .
for c in orion heir ant_ace fhelipe concrete_ml helayers eva hecate; do
    docker build -f compilers/$c/Dockerfile -t fhe-dnn-bench/$c:latest .
done
```

By default the scripts start each job in the compiler's image (`--docker`). Inside an
image (or an Apptainer/Singularity container built from it), pass `--local` instead.

### 3.2 Running experiments

| Goal                                          | Command                                                                                                     |
| --------------------------------------------- | ----------------------------------------------------------------------------------------------------------- |
| One compiler, one benchmark                   | `python scripts/run_compiler.py --compiler heir --bench tiny_mlp --params auto,fixed:P-small --threads 1,N` |
| One compiler, one category                    | `python scripts/run_compiler.py --compiler heir --category cnn --params auto,fixed:P-boot-A`                |
| **One compiler, all benchmarks** (full sweep) | `python scripts/run_all.py --sweep configs/sweeps/full.yaml --compiler heir`                                |
| **All compilers, all benchmarks**             | `python scripts/run_all.py --sweep configs/sweeps/full.yaml`                                                |
| All compilers, smoke benchmarks only          | `python scripts/run_all.py --sweep configs/sweeps/smoke.yaml`                                               |
| Pilot (smoke + ResNet-20)                     | `python scripts/run_all.py --sweep configs/sweeps/pilot.yaml`                                               |
| Several compilers                             | `python scripts/run_all.py --sweep configs/sweeps/full.yaml --compiler heir --compiler eva`                 |
| List the jobs without running                 | add `--dry-run` to `run_all.py`                                                                             |
| Quick check that every image works            | `python scripts/smoke_test.py --docker`                                                                     |
| Tables and plots from records                 | `python scripts/aggregate.py --raw results/raw`                                                             |
| Per-op reference costs (normalized cost)      | `python scripts/microbench.py --profile P-small --profile P-boot-A --profile P-boot-B` (Orion image)        |
| Lattice-estimator security check              | `docker run --rm -v "$PWD:/bench" fhe-dnn-bench/security:latest`                                            |

Common options:

| Option                                                      | Meaning                                                                              |
| ----------------------------------------------------------- | ------------------------------------------------------------------------------------ |
| `--params auto,fixed:P-small,fixed:P-boot-A,fixed:P-boot-B` | Parameter modes: compiler-chosen, or one of the shared profiles in `configs/params/` |
| `--threads 1,N`                                             | Thread counts; `N` = every core available to the job                                 |
| `--backend seal`                                            | Override the backend (HElayers: `seal`, `openfhe`, `lattigo`)                        |
| `--runs 5 --warmup 1`                                       | Minimum timed runs (5 for reported results) and warm-up runs; see section 5          |
| `--timeout 3600`                                            | Per-step limit in seconds; a job that exceeds it is recorded as `timeout`            |
| `--out results/raw`                                         | Records go to `<out>/<compiler>/`                                                    |
| `--force`                                                   | Re-run configurations that already have a record (default: skip, so runs resume)     |
| `--memory-limit 64g`                                        | Container memory cap (Docker mode)                                                   |
| `--no-aggregate`                                            | `run_all.py` only: skip the aggregation at the end                                   |

Compiler-specific settings are environment variables: `FHE_BENCH_CML_NBITS` (Concrete ML
quantization bits, default 5), `FHE_BENCH_HECATE_PASS` (`elasm`, `pars`, `eva`, `dacapo`)
and `FHE_BENCH_HECATE_WATERLINE` (default 40).

The sweeps in `configs/sweeps/` define what "all benchmarks" means:

| Sweep        | Benchmarks                                  | Params                            | Threads | Tracks            |   Jobs | Runnable |
| ------------ | ------------------------------------------- | --------------------------------- | ------- | ----------------- | -----: | -------: |
| `smoke`      | `tiny_mlp`, `dot_product`                   | auto, P-small                     | 1       | fixed-model       |     48 |       36 |
| `pilot`      | `tiny_mlp`, `resnet20_cifar10`              | auto, P-small, P-boot-A           | 1       | fixed-model       |     72 |       52 |
| `base-light` | smoke, general ML and kernel specs, base    | auto, P-small, P-boot-A, P-boot-B | 1, N    | fixed-model       |  1,056 |      628 |
| `base-cnn`   | the 12 CNN specs, base                      | auto, P-small, P-boot-A, P-boot-B | 1, N    | fixed-model       |  1,152 |      824 |
| `base-seq`   | RNN and transformer specs, base             | auto, P-small, P-boot-A, P-boot-B | 1, N    | fixed-model       |    480 |       92 |
| `full`       | all 28 specs, one-factor-at-a-time variants | auto, P-small, P-boot-A, P-boot-B | 1, N    | fixed-model       |  6,048 |    3,566 |

"Runnable" counts jobs that pass the support check; the rest are recorded as `unsupported`.

## 4. Running on Jubail (NYU Abu Dhabi HPC)

### 4.1 How the work is split

`run_all.py` runs timed jobs **one at a time on purpose**: two FHE jobs on the same node
compete for memory bandwidth and caches, which distorts both latencies. So the speed-up on
an HPC does not come from multithreading the runner. It comes from three things:

1. **Across compilers: a Slurm job array.** Each array task runs one compiler's sweep on
   its **own whole node** (`--exclusive`), so the 8 compilers run at the same time without
   interfering.
2. **Within a job: the FHE library's own threads.** The sweeps measure every
   configuration with `--threads 1` and `--threads N`. On an exclusive Jubail node, N is
   128 (one CPU = one core, no SMT). The harness pins each job to its cores with `taskset`
   and sets `OMP_NUM_THREADS`, `GOMAXPROCS` and the like.
3. **Resuming.** Finished configurations are skipped, so a task that reaches its time
   limit can simply be resubmitted.

```
submit.sh ──► sweep.sbatch (array 0-7) ──► node A: orion   ─┐
                                       ──► node B: heir     │  one job at a time per node,
                                       ──► ...              │  each at 1 and 128 threads
                                       ──► node H: hecate  ─┘
          ──► aggregate.sbatch (after the array ends) ──► results/aggregated/
```

The scripts are in [`scripts/hpc/jubail/`](../scripts/hpc/jubail/):

| File                | Purpose                                                                         |
| ------------------- | ------------------------------------------------------------------------------- |
| `env.sh`            | Paths, caches on `/scratch`, Singularity/Apptainer detection, `in_image` helper |
| `pull_images.sh`    | One-time conversion of the Docker images to `.sif` files (login node)           |
| `submit.sh`         | Submits the sweep array and the aggregation job                                 |
| `sweep.sbatch`      | One array task = one compiler on one exclusive node                             |
| `aggregate.sbatch`  | Tables and plots once all tasks have finished                                   |
| `microbench.sbatch` | Per-op reference costs on Lattigo (needed for the normalized cost)              |

### 4.2 Resources to request

Jubail's `compute` partition has 233 AMD EPYC 7742 nodes with 128 cores and 480 GB each,
plus 58 newer Bergamo nodes (EPYC 9754, 256 cores, 1 TB). One CPU is one core, the default
memory is 3.75 GB per CPU, the default walltime is 5 hours and the maximum is 7 days. Jobs
of 1–512 CPUs count as "medium", with at most 10 running at once, so 8 whole-node tasks fit.
Source: [Jubail system](https://crc-docs.abudhabi.nyu.edu/hpc/training/system.html) and
[job submission](https://crc-docs.abudhabi.nyu.edu/hpc/training/quick_start.html) pages.

| Job                      | Partition | Nodes × CPUs                          | Memory          | Walltime | Why                                                              |
| ------------------------ | --------- | ------------------------------------- | --------------- | -------- | ---------------------------------------------------------------- |
| Smoke test of the setup  | `preempt` | 8 × 128 (exclusive)                   | all (`--mem=0`) | 2 h      | Short and high priority; catches image or path problems          |
| Full sweep, per compiler | `compute` | 8 × 128 (exclusive), one per compiler | all (`--mem=0`) | 12 h     | Clean timings; bootstrapping profiles (N = 2^16) need tens of GB |
| Microbenchmark           | `compute` | 1 × 128 (exclusive)                   | all             | 2 h      | One-time reference costs                                         |
| Aggregation              | `compute` | 1 × 4                                 | default (15 GB) | 30 min   | Tables and plots only                                            |
| GPU                      | –         | –                                     | –               | –        | Not needed: no GPU backend is set up yet                         |

Do not request fewer cores per node for timed runs: a shared node gives noisy numbers.
Use whole nodes of **one node type** for all compilers, otherwise latencies are not
comparable. The scripts ask for 128-CPU nodes. To pin a type, list the node features with
`sinfo -o "%20N %f"` and add `#SBATCH --constraint=<feature>` to `sweep.sbatch`. Every
record also stores the CPU model, so a mixed run can be detected afterwards.

### 4.3 One-time setup

1. **Account.** Apply for a Jubail account and pass the HPC quiz (required before
   submitting jobs).
2. **Images.** Jubail has no Docker, so the Docker images are converted to Singularity /
   Apptainer `.sif` files:
   - Run the `docker-ci` workflow once on GitHub (Actions → docker-ci → Run workflow,
     compiler `all`). It builds every image and pushes all except HElayers to
     `ghcr.io/<your-github-user>/fhe-dnn-bench/<compiler>:latest`.
   - HElayers' license forbids redistribution, so build it on your own machine and copy
     the tar file to Jubail:
     ```bash
     docker build -f docker/base/Dockerfile -t fhe-dnn-bench/base:latest .
     docker build -f compilers/helayers/Dockerfile -t fhe-dnn-bench/helayers:latest .
     docker save fhe-dnn-bench/helayers:latest -o helayers.tar
     scp helayers.tar <NetID>@jubail.abudhabi.nyu.edu:/scratch/<NetID>/fhe-dnn-bench-sif/
     ```
3. **Repository and images on `/scratch`.** Jobs must not run from `/home`. On a login node:
   ```bash
   ssh <NetID>@jubail.abudhabi.nyu.edu
   cd $SCRATCH
   git clone <this-repo> fhe-dnn-bench && cd fhe-dnn-bench   # submodules are not needed here
   module avail singularity apptainer                         # confirm the module name
   # if the GHCR packages are private: apptainer remote login -u <github-user> docker://ghcr.io
   GHCR_OWNER=<github-user> bash scripts/hpc/jubail/pull_images.sh
   ```
   This writes `base.sif` and one `<compiler>.sif` per compiler to
   `$SCRATCH/fhe-dnn-bench-sif` (tens of GB in total; the scratch quota is 5 TB).
   It also downloads HEIR's Go modules, because compute nodes may have no internet access.

### 4.4 Submitting

```bash
cd $SCRATCH/fhe-dnn-bench

# 1. Test the whole chain on the smoke sweep (about 15-30 min once the jobs start)
SWEEP=$PWD/configs/sweeps/smoke.yaml PARTITION=preempt TIME=02:00:00 \
    bash scripts/hpc/jubail/submit.sh

# 2. Per-op reference costs for the normalized cost (once)
REPO=$PWD sbatch --export=ALL scripts/hpc/jubail/microbench.sbatch

# 3. Calibrate on the pilot sweep (tiny_mlp + ResNet-20, 1 thread)
SWEEP=$PWD/configs/sweeps/pilot.yaml bash scripts/hpc/jubail/submit.sh

# 4. Base point of every benchmark, in three slices (submit them one after another,
#    or together if you can hold 24 nodes; Jubail runs at most 10 medium jobs at once)
SWEEP=$PWD/configs/sweeps/base-light.yaml bash scripts/hpc/jubail/submit.sh
SWEEP=$PWD/configs/sweeps/base-seq.yaml   bash scripts/hpc/jubail/submit.sh
SWEEP=$PWD/configs/sweeps/base-cnn.yaml   TIME=7-00:00:00 bash scripts/hpc/jubail/submit.sh

# 5. Full evaluation with the one-factor-at-a-time variants (default sweep)
bash scripts/hpc/jubail/submit.sh

# Variants
COMPILERS="heir eva" bash scripts/hpc/jubail/submit.sh                  # a subset
SWEEP=$PWD/configs/sweeps/pilot.yaml bash scripts/hpc/jubail/submit.sh  # another sweep
```

Monitoring and results:

```bash
squeue -u $USER                       # queued and running tasks
sacct -j <array-id> --format=JobID,State,Elapsed,MaxRSS
tail -f logs/fhe-sweep-<array-id>_<task>.out
ls results/raw/*/ | wc -l             # records written so far, all compilers
tail -n 3 results/raw/orion/results.jsonl   # Orion's latest results, one JSON per line
```

Results appear as the sweep progresses, not at the end. As soon as a configuration
finishes (or is found unsupported), two things are written in its compiler's folder:

```
results/raw/<compiler>/<run_id>.json    the full record of that configuration
results/raw/<compiler>/results.jsonl    one line appended per finished configuration
```

`results.jsonl` is JSON Lines: each line is a complete JSON record, so the file is valid
to read at any moment, even mid-sweep (`pandas.read_json(path, lines=True)`). The
per-run files are what resuming and `aggregate.py` use. After a `--force` rerun, a
`run_id` can appear twice in `results.jsonl`; the last line is the current one. The job
log also prints one line per configuration, with its status, median latency and
precision.

When the aggregation job finishes, the tables are in `results/aggregated/` (`summary.csv`,
`support_matrix.csv`, `runs.parquet`) and the plots in `results/aggregated/plots/`. If a
task hits its time limit, run `submit.sh` again: finished configurations are skipped.

The security check runs in the SageMath image (`docker/security`), which `docker-ci` does
not build. Build it with Docker, convert it like HElayers (`docker save` →
`apptainer build security.sif docker-archive://security.tar`), then run
`apptainer run --bind $PWD:/bench security.sif` in a small batch job.

### 4.5 Housekeeping

- `/scratch` deletes files not accessed for 90 days: copy `results/` to `$ARCHIVE` when a
  campaign ends (as a tar file; archive is reachable from login nodes only).
- Each array task writes one log file in `logs/`; the full sweep produces about 10,000 small
  JSON records in `results/raw/<compiler>/` (well within the 500K-file quota).
- Run nothing heavier than `pull_images.sh` on login nodes.

### 4.6 How long it should take

The estimates below are scaled from the measured smoke runs on the 2-vCPU validation VM
(see `VALIDATION.md`) and from published single-thread latencies of bootstrapped CNNs.
None of the network benchmarks has run under encryption yet. Treat these as orders of
magnitude, and replace them with the pilot's numbers (step 3 of section 4.4).
Queue waiting time is not included.

A *job* is one configuration: compiler × benchmark × variant × params × backend ×
threads × track. The sweeps run the fixed-model track only: every implementation is the
fixed-model network, so an open-track run would repeat it exactly (such jobs are recorded
as `unsupported`). Each job is key generation, 1 warm-up and 5 timed runs, capped at
`timeout_s` = 1 h. Jobs run one at a time per node, so a compiler's wall time is the sum
of its jobs' times.

| Sweep | Runnable jobs (of total) | Largest per-compiler share | Wall time (8 nodes, one per compiler) |
| --- | ---: | --- | --- |
| `smoke` | 36 (48) | HElayers 12 | 10–20 min |
| `pilot` | 52 (72) | HElayers 18 | 2–6 h (ResNet-20 dominates) |
| `base-light` (smoke, general ML, kernels) | 628 (1,056) | HElayers 192, Orion 162 | half a day to a day |
| `base-seq` (RNN, transformers) | 92 (480) | HEIR 40 | 1–2 days |
| `base-cnn` (12 CNNs) | 824 (1,152) | HElayers 288, Orion 216, others ≤ 96 | 2–3 days for HEIR, ANT-ACE and Fhelipe; 5–7 days for Orion and HElayers |
| `full` (all variants) | 3,566 (6,048) | HElayers 1,104, Orion 900 | 2–4 weeks |

How these numbers are built:

* **Light jobs** take 1–5 min: smoke, kernels, LeNet, LoLa-MNIST and the MLP. Key
  generation for the bootstrapping profiles dominates.
* **Bootstrapped CNNs at 1 thread** (ResNet-20/32, SqueezeNet, AlexNet, MobileNet-v1,
  LoLa-CIFAR) take minutes per inference, so 15–60 min per job. VGG-16, ResNet-18,
  YOLOv1, MobileNet-v2 at 224 and the transformers will mostly reach the 1 h timeout at
  1 thread and take 10–40 min at 128 threads. About 35 min per CNN job on average.
* **Cheap configurations get up to 30 timed runs** (section 5.2), which adds at most
  one minute each: a few hours in total per compiler for `base-light`.
* **Infeasible configurations finish fast.** Many fixed profiles (P-small on a ResNet,
  for example) fail at compile time within seconds, so the upper ends above are
  pessimistic.

To bring the long tasks under Jubail's 7-day limit:

* **Split the large compilers.** Run HElayers' backends as separate tasks, or submit
  `COMPILERS="orion"` and `COMPILERS="helayers"` with their own `TIME=7-00:00:00`.
  Resubmitting continues where a task stopped.
* **Run `base-*` first.** Start `full` only for the benchmarks you need variants of: copy
  `full.yaml` and set `benchmarks: [...]`.
* **Shorten the long configurations.** For a first pass, set `runs: 3` and
  `threads: [N]`. Single-thread numbers of the big networks are mostly timeouts anyway.
* **Memory.** HEIR on YOLOv1 and Swin, and Concrete ML on 224×224 inputs, may need the
  1 TB Bergamo nodes. A job killed for lack of memory is recorded as `oom`; it does not
  stop the task.

### 4.7 Orion: Table 2 of its paper

`Slurm scripts/` holds a ready-to-submit reproduction of Table 2 of the Orion paper:
its 13 rows (MLP, LoLa, LeNet on MNIST; AlexNet, VGG-16, ResNet-20 on CIFAR-10 with ReLU
and with SiLU; MobileNet and ResNet-18 on Tiny ImageNet; ResNet-34/50 on ImageNet), each
with Orion's own model and one parameter set taken from Orion's repository. It follows
section 5 with no time limit. Its README gives the resources and the expected time
(about one day); the exact benchmark configurations are in
[`configs/sweeps/orion-table2.yaml`](../configs/sweeps/orion-table2.yaml).

It installs Orion natively (no container) with a one-time setup script:

```bash
bash "Slurm scripts/setup_orion.sh"          # once, on a login node
bash "Slurm scripts/setup_train_gpu.sh"      # once: GPU environment to train the networks
THEN_INFERENCE=1 bash "Slurm scripts/submit_train_table2.sh"   # train on GPUs, then Table 2
```

### 4.8 Not yet tested on Jubail

The Slurm scripts were checked for syntax and dry-run with stub commands, and the thread
pinning was tested inside a restricted CPU set. They have not run on Jubail itself, and the
Docker images have not been built yet. The smoke submission in step 1 of section 4.4 is
the real test. Likely issues to look for in its logs:

- **Module name:** `singularity` vs `apptainer`; `env.sh` tries both.
- **Private GHCR packages:** need `apptainer remote login` before pulling.
- **No internet on compute nodes:** HEIR's Go modules are pre-fetched by
  `pull_images.sh` for this reason.

## 5. Evaluation protocol

This is the protocol the sweeps follow. It combines what FHE benchmarking work does in
practice with the statistical rules of Hoefler and Belli (SC15) for reporting
performance. The parts marked *(automatic)* are done by the framework; the others are
choices for whoever runs and reports the experiments.

### 5.1 What one configuration measures

A configuration is one compiler × benchmark × variant × parameters × backend × threads.
For each one, the harness runs these steps:

1. **Compile once,** including key generation where the compiler does it at compile time.
   The compile time is a feasibility gate (`timeout_s`), not a ranking metric.
   *(automatic)*
2. **One warm-up run,** discarded. It loads keys, fills caches and triggers lazy
   allocation. HEBench uses the same single warm-up iteration in its latency tests.
   *(automatic)*
3. **Timed runs** (section 5.2). Each run encrypts, evaluates and decrypts every
   benchmark input (1–4 samples, `inputs_generator.count`). Latency is the evaluation
   time divided by the number of samples. *(automatic)*
4. **Accuracy over every timed run and every sample:** CKKS noise is random, so the
   reported precision is the worst case, not one lucky run. *(automatic)*

### 5.2 Number of timed runs

FHE inference times span five orders of magnitude, from 0.1 s for a kernel to an hour
for a large network on one thread. A fixed count is either too few for the cheap
configurations or unaffordable for the expensive ones. So the sweeps use a minimum count
plus a time budget:

| Setting | Value | Effect |
|---|---|---|
| `runs` | 5 | Minimum timed runs for every configuration |
| `min_time_s` | 60 | More runs are added until the timed runs add up to 60 s... |
| `max_runs` | 30 | ...but at most 30 |
| `warmup` | 1 | Discarded run before timing |

In practice:

| Time per run | Timed runs | Interval reported for the median |
|---|---|---|
| under 2 s | 30 | [x₍₁₀₎, x₍₂₁₎], 95.7 % |
| 2–12 s | 5–30 (≈ 60 s of runs) | ≥ 95 % once n ≥ 6 |
| over 12 s | 5 | [min, max], 93.75 % |

Why these numbers:

- **30 runs for cheap configurations** matches common practice for compilers measured in
  seconds. For example, CHEHAB repeats every experiment 30 times and reports the median.
  This costs at most 60 s per configuration.
- **5 runs as the minimum** is the smallest count for which the range [min, max] is a
  meaningful confidence interval for the median: with n runs it covers the true median
  with probability 1 − 2·(1/2)ⁿ, that is 93.75 % for n = 5 and only 75 % for n = 3. Five
  runs of a one-hour network already take five hours, so more is not affordable for the
  large networks.
- **Median and an order-statistic interval, not mean ± standard deviation.** Timing
  distributions are skewed (OS jitter, page faults, frequency changes) and few runs
  cannot show whether they are normal. The interval is distribution-free, as Hoefler and
  Belli recommend. Each record has `latency_s.median`, `ci_low`, `ci_high` and
  `ci_coverage`, plus the IQR, min and max. *(automatic)*

The smoke sweep keeps exactly 5 runs (`max_runs` not set): it tests the chain, not
performance.

### 5.3 Environment

- **Same node type for every configuration** (one Jubail CPU model), the **whole node per
  job** (`--exclusive`), and **one job at a time per node**, so jobs do not share memory
  bandwidth. *(automatic, `sweep.sbatch`)*
- **Threads:** every configuration at 1 thread (cost of the computation) and at N = all
  cores (best latency on the node). Report both: 1-thread numbers compare compilers;
  N-thread numbers also reflect each library's parallelism. *(automatic)*
- **Pinning** with `taskset`, and the CPU governor, turbo and SMT state recorded in every
  record. *(automatic)* Ask the Jubail admins whether the governor can be fixed to
  `performance`; otherwise record it and say so when reporting.
- **Replication across nodes:** after the sweep, rerun a random 10 % of the `ok`
  configurations with `--force` on other nodes. Node-to-node differences larger than the
  intervals mean the comparison must use per-node normalization, or the differences must
  be reported. *(manual)*

### 5.4 Limits and failures

- **Time limit:** `timeout_s` = 1 h per configuration (compile + warm-up + timed runs).
  With 1 warm-up and 5 timed runs, one inference may take about 8 min before the
  configuration times out. The large networks at 1 thread will mostly hit this limit;
  that is a result (`timeout`), not an error. To obtain 1-thread numbers for them, run a
  separate slice with a larger `timeout_s` (for example 6 h) and `runs: 3`. Report
  `ci_coverage` (75 %), because three runs give only a weak interval.
- **Memory:** a job killed by the out-of-memory killer is recorded as `oom`.
  *(automatic)*
- **Failures are results:** every configuration writes a record (`compile_fail`,
  `run_fail`, `timeout`, `oom`, `wrong_output`, `unsupported`). Report them next to the
  latencies, not only the successes.

### 5.5 Accuracy, security and comparability

- **Accuracy:** a configuration counts as successful only if `precision_bits` meets the
  spec's threshold (`wrong_output` otherwise). Compare latencies only between successful
  configurations of the same benchmark. `rel_precision_bits` is reported for context.
- **Security:** compare at ≥ 128-bit security only. Run `estimate_security.py` in the
  SageMath image after the sweep: bootstrapping parameters (N = 2¹⁶) are beyond the HE
  Standard table and stay `unverified` until then. Report flagged configurations
  separately.
- **Schemes:** Concrete ML (TFHE, quantized) is its own track and is never ranked against
  CKKS compilers.
- **Parameters:** `auto` measures each compiler with the parameters it chooses; `fixed`
  imposes the same profile on all. Use `fixed` to compare the compilers' code generation,
  and `auto` to compare them end to end.

### 5.6 Reporting

- **Per configuration:** the median latency with its interval (`ci_low`–`ci_high`) and
  the number of runs. Also report precision, peak RAM, key size, and compile time as a
  feasibility figure.
- **Comparing two compilers on one benchmark:** use the ratio of medians. Call one faster
  only when the intervals do not overlap; otherwise report "no measurable difference".
- **Summarizing across benchmarks:** use the geometric mean of per-benchmark ratios (the
  arithmetic mean of ratios depends on which compiler is the baseline). State how many
  benchmarks each compiler completed, because a summary over only the successes favours
  compilers that fail on hard benchmarks.
- **Normalized cost** (op counts × Lattigo per-op costs) explains *why* latencies differ.
  It is reported only when every counted op has a cost; Orion's is empty (see
  `METRICS.md`).
- **Environment:** CPU model, cores used, governor/turbo/SMT, compiler commits
  (`compiler_commit`) and parameters, all of which are in every record.

Sources: T. Hoefler and R. Belli, *Scientific Benchmarking of Parallel Computing Systems:
Twelve ways to tell the masses when reporting performance results*, SC15; HEBench
documentation (hebench.github.io, statistics and summary format); CHEHAB RL
(arXiv:2601.19367, evaluation methodology); FHE Benchmarking Suite (fhe-benchmarking.org).
