# Slurm scripts

Ready-to-submit evaluations for Jubail (NYU Abu Dhabi). They use the same images,
`env.sh` and result layout as `scripts/hpc/jubail/` (see `docs/RUNNING.md`, section 4)
and follow the evaluation protocol of `docs/RUNNING.md`, section 5.

## Orion on its paper's networks: `orion_paper.sbatch`

```bash
cd $SCRATCH/fhe-dnn-bench
bash "Slurm scripts/submit_orion_paper.sh"       # 30 configurations + aggregation
squeue -u $USER                                    # progress
tail -f results/raw/orion/results.jsonl            # results, one line per configuration
```

Prerequisite: the one-time setup of `docs/RUNNING.md` section 4.3, in particular
`$SCRATCH/fhe-dnn-bench-sif/orion.sif` and `base.sif`.

### What it runs

The sweep is `configs/sweeps/orion-paper.yaml`: 10 benchmarks × 3 parameter profiles at
1 thread = 30 configurations.

| Benchmark | Orion paper (Table 2) |
|---|---|
| `resnet18_cifar10` at resolution 64 | ResNet-18, Tiny ImageNet |
| `mobilenet_v1_tinyimagenet` | MobileNet, Tiny ImageNet |
| `resnet20_cifar10` | ResNet-20, CIFAR-10 |
| `vgg16_cifar10` | VGG-16, CIFAR-10 |
| `alexnet_cifar10` | AlexNet, CIFAR-10 |
| `lenet5_mnist`, `mlp_mnist`, `lola_mnist` | LeNet, MLP, LoLa, MNIST |
| `tiny_mlp`, `dot_product` | smoke benchmarks |

Not included for now: YOLOv1, ResNet-34/50 on ImageNet, and the transformers.

- **Parameters:** `P-boot-A` (Orion's ResNet configuration: N = 2^16, 10 levels after
  bootstrapping), `P-boot-B` (2 fewer levels, so more bootstraps) and `P-small`
  (N = 2^13, no bootstrapping). Orion has no automatic parameter selection. With
  `P-small`, a network that needs bootstrapping is recorded as `compile_fail` within
  minutes.
- **One thread only:** Orion's Go backend has no parallel code, so N-thread runs would
  repeat the 1-thread ones. The Orion paper also reports single-threaded times.
- **Runs (section 5.2):** 1 warm-up, then at least 5 timed runs and more until they add
  up to 60 s, at most 30. In practice the MNIST networks and smoke benchmarks get 30
  runs, and LeNet and every bootstrapped network get 5. Each run evaluates every input of
  the benchmark (4 for the MNIST networks, 2 for the CIFAR and Tiny ImageNet ones).
- **No time limit** per configuration (`timeout_s: null`). The only limit is Jubail's
  maximum walltime of 7 days per task, far above the longest expected configuration
  (about 1 day).

### Resources

| | |
|---|---|
| Partition | `compute` (AMD EPYC 7742: 128 cores, 480 GB per node) |
| Per configuration | one whole node (`--exclusive --mem=0`), alone on it |
| In parallel | 10 configurations at once (`--array=0-29%10`): Jubail's limit of 10 running medium jobs per user |
| Walltime | 7 days (the maximum), so effectively no limit |

Each configuration has the whole node to itself even though it uses one core. This
keeps other jobs from sharing memory bandwidth, which would distort the latency. It also
leaves the bootstrapped networks all of the node's memory: Orion keeps every encoded
weight in RAM, and the paper ran on a 512 GB machine. If ResNet-18 is recorded as `oom`,
rerun only that task on a 1 TB Bergamo node. Look up its feature name with
`sinfo -o "%20N %f"`, then run, for example:

```bash
CONSTRAINT=<feature> INDICES=0,1 bash "Slurm scripts/submit_orion_paper.sh"
```

Bergamo is a different CPU model (EPYC 9754), so note it when comparing latencies.

### Expected time

The estimate starts from the single-threaded latencies of the Orion paper (Table 2,
Intel Xeon Platinum 8581C) and applies these adjustments:

- **CPU speed:** × 1.5 for Jubail's EPYC 7742, which is slower per core.
- **ReLU instead of SiLU for ResNet-18:** × 2. The paper's ResNet-18 uses SiLU; our
  ResNet-18 uses ReLU, and the paper's ReLU/SiLU ratio for ResNet-20 is about 2.
- **More bootstraps with `P-boot-B`:** × 1.25.

A configuration costs compile and key generation, plus (1 warm-up + 5 runs) × inputs ×
latency.

| Configuration (P-boot-A) | Latency per inference | Inferences | Time |
|---|---|---|---|
| ResNet-18, Tiny ImageNet | ≈ 72 min | 12 | ≈ 15 h (P-boot-B ≈ 19 h) |
| MobileNet-v1, Tiny ImageNet | ≈ 22 min | 12 | ≈ 5 h (P-boot-B ≈ 6 h) |
| ResNet-20, CIFAR-10 | ≈ 15 min | 12 | ≈ 3.3 h (P-boot-B ≈ 4 h) |
| VGG-16, CIFAR-10 | ≈ 15 min | 12 | ≈ 3.2 h (P-boot-B ≈ 4 h) |
| AlexNet, CIFAR-10 | ≈ 5 min | 12 | ≈ 1 h (P-boot-B ≈ 1.3 h) |
| LeNet, MLP, LoLa, smoke | under 5 s | 24–124 | a few minutes each |
| any deep network with `P-small` | – | – | minutes (`compile_fail`) |

The 10 bootstrapped configurations are the longest, and all of them start within the
first hour (the sweep lists them first). Everything except ResNet-18 finishes within
about 6 hours, so **the whole task should take about 19 hours**, the time of ResNet-18
with `P-boot-B`, plus queue time. In total it uses about 65 node-hours.

Treat this as an order of magnitude: **expect 12 to 30 hours**. The uncertainty comes
from:

- Jubail's per-core speed;
- our activation polynomials, which differ from Orion's own;
- Orion's compile and key-generation time for the large networks.

The first configurations to finish (the smoke benchmarks, the MNIST networks and
AlexNet) show the real speed within the first hour or two. Compare them with the paper
to correct the estimate.
