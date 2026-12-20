# Slurm scripts

Ready-to-submit Slurm evaluations for Jubail (NYU Abu Dhabi). These scripts install
some compilers natively and follow the result layout and evaluation protocol in
[`docs/RUNNING.md`](../docs/RUNNING.md).

## Orion: Table 2 of its paper, `orion_table2.sbatch`

The Orion Table 2 sweep and setup scripts are described below. The benchmark
configurations are in `configs/sweeps/orion-table2.yaml`.

```bash
cd $SCRATCH/fhe-dnn-bench                         # the repository, on /scratch
bash "Slurm scripts/setup_orion.sh"                # once, login node: Orion, datasets, torchvision weights
bash "Slurm scripts/setup_train_gpu.sh"            # once, login node: GPU training environment
THEN_INFERENCE=1 bash "Slurm scripts/submit_train_table2.sh"   # 11 trainings (GPU) + 13 Table 2 rows (CPU)
squeue -u $USER                                    # progress
ls -l data/weights/                                # trained weights, as they finish
tail -f results/raw/orion/results.jsonl            # results, one line per row
```

With `THEN_INFERENCE=1`, each Table 2 row waits only for its own network's training
(Slurm dependency); the ImageNet rows, which use torchvision's weights, start at once.
There is nothing to wait for by hand.

`setup_orion.sh` installs Orion natively, with no container:

- **Where:** a Python environment at `$SCRATCH/envs/fhe-orion`, holding CPU-only
  PyTorch, Orion at the pinned commit, and this framework.
- **Go:** installed under `$SCRATCH/tools/go` if the cluster has no Go 1.23 or newer.
  Orion needs it to build its Lattigo backend.
- **Datasets:** MNIST, CIFAR-10 and Tiny ImageNet (about 470 MB, once) into
  `data/datasets/` (or `$FHE_BENCH_DATASETS`).
- **Check:** it ends with one tiny encrypted run and stops with an error if that run
  fails.

The first time it runs, the submit script moves the records of the earlier Orion
sweeps to `results/raw/orion/archive-pre-table2/`, so the tables hold Table 2 only.

### What it runs

The sweep is `configs/sweeps/orion-table2.yaml`: the 13 rows of Table 2, each with
Orion's own model class (`orion.models`), the paper's activation and one parameter set.
The 13 benchmark configurations are defined in
`configs/sweeps/orion-table2.yaml`.

| Rows | Network, dataset | Activation | Parameters | Memory | Keys and weights |
|---|---|---|---|---|---|
| MLP, LoLa | MNIST | x² | `orion-mnist` (N = 2^13) | 16G | RAM |
| LeNet-5 | MNIST | x² | `orion-lenet` (N = 2^14) | 64G | RAM |
| AlexNet ×2 | CIFAR-10 | ReLU, SiLU | `orion-resnet` (N = 2^16) | 384G | RAM |
| VGG-16 ×2 | CIFAR-10 | ReLU, SiLU | `orion-resnet` | 700G | RAM (disk if refused) |
| ResNet-20 ×2 | CIFAR-10 | ReLU, SiLU | `orion-resnet` | 64G | RAM |
| MobileNet | Tiny ImageNet | SiLU | `orion-resnet` | 384G | RAM |
| ResNet-18 | Tiny ImageNet | SiLU | `orion-resnet` | 700G | RAM (disk if refused) |
| ResNet-34, ResNet-50 | ImageNet (1 synthetic image) | SiLU | `orion-resnet` | 300G / 384G | disk (HDF5) |

- **Parameters:** taken from Orion's repository as linked by the paper (March 2025):
  `mlp.yml` for the MNIST networks, `resnet.yml` (H = 192) for every CNN, as Orion's own
  examples do. LeNet has no published config; `orion-lenet` is the smallest secure ring
  that fits its depth without bootstrapping.
- **Activations:** ReLU is Orion's minimax composite of degrees 15, 15, 27; SiLU is a
  degree-127 Chebyshev polynomial, as in the paper.
- **Disk:** the paper says Orion can keep keys and diagonals on disk for large networks,
  without naming them. The ImageNet rows use it. VGG-16 and ResNet-18 ask for 700G in
  RAM; if Slurm refuses that (384G is the most a regular node gives a job), the submit
  script resubmits them on disk with 384G and says so. The time spent loading is
  recorded apart: `extra.io_s` and `extra.latency_excl_io_s` next to the full latency.
  The HDF5 files are deleted when the job ends.
- **One thread only**, as in the paper. Orion's Go backend has no parallel code.
- **Runs (section 5.2):** 1 warm-up, then at least 5 timed runs and more until they add
  up to 60 s, at most 30. One image per run. The ImageNet rows run a **single
  inference**, as in the paper (set in their specs).
- **No time limit** (`timeout_s: null`) apart from Jubail's 7-day walltime.
- **Weights:** trained (11 networks, see below) or torchvision's pretrained ResNet-34/50
  (ImageNet rows, not fine-tuned). Every record says which weights it used
  (`extra.artifact.weights`: source, file hash, clear test accuracy). A row whose spec
  declares weights refuses to run without them. Records made with other weights (e.g.
  untrained ones from before) are moved to `results/raw/orion/archive-other-weights/` at
  submission, so those rows run again.

If a row is recorded as `oom`, rerun it on disk on a regular node:

```bash
FORCE=1 ORION_IO_MODE=save MEM=384G INDICES=<row> bash "Slurm scripts/submit_orion_table2.sh"
```

Rows and their indices: `python scripts/run_all.py --sweep configs/sweeps/orion-table2.yaml --dry-run`.

### Training the networks: `submit_train_table2.sh`

Orion publishes no trained weights for these networks (only for HE-LRM). The paper
trains them with PyTorch, and for ImageNet loads torchvision's weights and fine-tunes.
Here:

- **11 networks** (MNIST, CIFAR-10, Tiny ImageNet; ReLU and SiLU separately) are
  trained in cleartext with Orion's own training loop (`orion.core.utils.train`: SGD,
  momentum 0.9, weight decay 5e-4, cosine schedule, best test accuracy kept) on Orion's
  data loaders and augmentation, with the row's activation in place. CIFAR-10 and Tiny
  ImageNet: 200 epochs at learning rate 0.1 (Orion's defaults); MNIST (x² activations):
  50 epochs at 0.01. Each spec holds its settings (`torch_model.weights.train`).
- **ResNet-34/50:** torchvision's ImageNet weights, renamed to Orion's layer names, no
  fine-tuning (that would need the 140 GB ImageNet training set).
- Output: `data/weights/<row>.pt` with the test accuracy, epochs and GPU used. A run
  that ends near chance accuracy is reported as failed.

`setup_train_gpu.sh` makes a separate environment with a CUDA PyTorch (Orion's FHE
library is not needed for training). It uses the cluster's PyTorch module if you pass
its name (`TORCH_MODULE=<module>`, see `module avail pytorch`); otherwise it installs
PyTorch from PyPI, about 2.5–3 GB under `$SCRATCH`.

GPU placement is set at submission (defaults: `PARTITION=nvidia GRES=gpu:a100:1`, at
most 8 at once, 2-day limit per network):

```bash
PARTITION=<partition> ACCOUNT=<account> GRES=gpu:1 THEN_INFERENCE=1 \
    bash "Slurm scripts/submit_train_table2.sh"
# which partitions/accounts you may use:
sacctmgr -n show assoc user=$USER format=account%20,partition%20,qos%40
sinfo -o "%20P %30G %12l %6D %N"
```

Expected training time on one A100 each (a V100 is about 2× slower):

| Networks | Epochs | Time each |
|---|---|---|
| MLP, LoLa, LeNet (MNIST) | 50 | 5–15 min |
| ResNet-20, AlexNet ×2 each (CIFAR-10) | 200 | 0.5–1 h |
| VGG-16 ×2 (CIFAR-10) | 200 | 1–1.5 h |
| MobileNet (Tiny ImageNet) | 200 | 2–4 h |
| ResNet-18 (Tiny ImageNet) | 200 | 4–6 h |

With 8 GPUs at once, all 11 are done in **about 6 hours** (ResNet-18 sets it). Data
loading, not the GPU, limits the small networks, so these are estimates; the first
epochs in `logs/t2-train-*.out` show the real pace.

### Resources and expected time

Each row runs alone on a whole `compute` node (`--exclusive`), so no other job shares
its memory bandwidth. The estimate is the paper's single-threaded time per image × 1.5
for Jubail's slower cores, plus compile time.

| Rows | Per inference | Inferences | Job time |
|---|---|---|---|
| MNIST (3) | 0.4–4.4 s | up to 31 | minutes |
| AlexNet ReLU / SiLU | 8.4 / 4.8 min | 6 | ~1.5 / 1 h |
| VGG-16 ReLU / SiLU | 15 / 10 min | 6 | ~2.5 / 2 h |
| ResNet-20 ReLU / SiLU | 15 / 7.5 min | 6 | ~2 / 1 h |
| MobileNet | 22 min | 6 | ~3 h |
| ResNet-18 | 36 min | 6 | ~5 h |
| ResNet-34 | ~6 h | 1 | ~8 h |
| ResNet-50 | ~13.5 h | 1 | ~16 h |

The `default` account caps running jobs at 1024 CPUs (a whole node counts 256) and
3840 GB of memory shared by its users, so about 4 rows run at once and the others
queue. The sweep lists the longest rows first, so ResNet-50 starts at once and the
other rows (about 26 h in total) fit beside it in the 3 other slots. **About one day
of wall time**, set by ResNet-50, plus queue time; about 45 node-hours. Training does
not lengthen it: ResNet-50 does not wait for training, and the last row to be trained
(ResNet-18, ~6 h) then needs ~5 h of inference, well within ResNet-50's ~16 h.
Treat it as an order of magnitude: the MNIST rows and ResNet-20 SiLU finish first and
show the real speed against the paper.

## Table 2 on ANT-ACE, Fhelipe and Orbit

The same 13 rows (networks, weights and activation polynomials as Orion's), on the three
other compilers. Sweep definitions are in `configs/sweeps/table2-others-small.yaml`
and `configs/sweeps/table2-others-large.yaml`.

| File | Role |
|---|---|
| `setup_ant_ace.sh`, `setup_fhelipe.sh`, `setup_orbit.sh` | one-time native builds (conda-forge envs under `$SCRATCH/envs`) |
| `_setup_common.sh`, `fetch_compilers.sh` | shared by the setups: sources, micromamba, graph export |
| `compiler_env.sh` | environment of one compiler (`COMPILER=...`), sourced by the jobs |
| `table2_job.sbatch` | one (compiler, row) job |
| `submit_table2_small.sh` | MNIST rows on the c2 reservation (`configs/sweeps/table2-others-small.yaml`) |
| `large_job_package.sbatch` | the other 10 rows on Orion (rows not yet recorded), Orbit, ANT-ACE, Fhelipe, in that priority order; ImageNet at 1000G: submits, watches (OOM ladder), aggregates (`table2-others-large.yaml`, `orion-table2.yaml`) |
| `orion_job_package.sbatch` | Orion on MNIST, CIFAR-10 and Tiny ImageNet rows in one package (c2 for MNIST, OOM ladder, disk fallback) |
