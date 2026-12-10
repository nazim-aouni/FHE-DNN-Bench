# Benchmark implementations (iteration 3)

Every benchmark gathered so far (Orion's networks and the specs drawn from the other
compilers' papers and examples) is now implemented for every compiler whose front end
can express it. None of the compilers was modified: each implementation uses only the
compiler's public front end at the pinned commit. Where a front end cannot express a
benchmark, the benchmark is marked `unsupported` in `compilers/<name>/support.yaml`
with the reason. Those benchmarks are listed in section 4.

The implementations have **not been compiled or run under encryption**. They were checked
in plaintext only (section 5). The first encrypted runs will be the HPC sweep.

## 1. How the benchmarks are implemented

One model definition is shared, and each compiler gets its own translator from it.

```
benchmarks/<category>/<id>.yaml        spec: architecture, variants, input/weight seeds
        │
utils/models/ (fhe_dnn_bench.models)    shared graph IR, model zoo, weights, reference
        │
compilers/<c>/benchmarks/<c>_graph.py   translator into the compiler's own front end
        │
compilers/<c>/benchmarks/<cat>/<id>/model.py   (Fhelipe: app.py) thin entry file
```

* **Spec → graph.** Each spec has an `architecture: {builder: ..., ...}` field that picks
  a builder in `utils/models/zoo.py`. A spec variant (for example `activation`,
  `resolution` or `seq_len`) is passed to the builder, so a variant changes the network,
  not only a label. The builders follow the upstream definitions; the source is named
  in each builder's docstring (for example `orion/models/resnet.py`, `fheapps/lola`, or
  the Fhelipe and HELR papers).
* **Weights and inputs.** These are deterministic (SplitMix64 from the spec's seeds).
  BatchNorm statistics, activation input ranges, polynomial coefficients and Newton
  starting points are calibrated once on the benchmark inputs. The results are cached
  in `data/models/<id>-<hash>.npz`, together with the reference outputs. Every compiler
  receives the same arrays through `load_weights(spec)`.
* **Fixed-model activations** are the same polynomials for every CKKS compiler, so all
  of them compute the same function:

  | Graph op | Polynomial |
  |---|---|
  | `square` | x² |
  | `relu` | 0.5x(1 + f⁴(x/B)), f the degree-7 sign polynomial (Cheon et al.) |
  | `silu`, `gelu`, `sigmoid`, `tanh` | degree-15 Chebyshev interpolant on [−B, B] |
  | `softmax` | (1 + (x−c)/2ʳ)^(2ʳ), then a Newton inverse |
  | `layernorm`, `rmsnorm` | Newton inverse square root |

  B is a power of two covering the calibrated range. Concrete ML is the exception: it
  turns each activation chain into a TFHE table lookup.
* **Exact rewrites.** Some front ends need rewrites; each was checked to change outputs
  by less than 1e-12:
  * BatchNorm folding;
  * merging concatenated convolutions (SqueezeNet's fire modules);
  * expanding grouped convolutions;
  * replacing pools with convolutions.

| Compiler | Translator | What a benchmark becomes |
|---|---|---|
| Orion | `orion_graph.py` | `orion.nn` network (Conv2d, Linear, BatchNorm, AvgPool2d, Add, Mult, Extract, `on.Activation`); ReLU as a sign-polynomial composite |
| Concrete ML | `cml_graph.py` | torch module for `compile_torch_model` (post-training quantization) |
| ANT-ACE | `ace_graph.py` | ONNX limited to the operators its importer registers (`air_stmt.h`) |
| HElayers | `helayers_graph.py` | ONNX limited to the operators the pinned wheel accepts (probed) |
| HEIR | `heir_graph.py` | linalg-on-tensors MLIR for `--torch-linalg-to-ckks`, weights as `dense_resource` |
| EVA | `eva_graph.py` | single-ciphertext vector program (diagonal method with baby-step giant-step) |
| Hecate | `hecate_graph.py` | the same vector program, traced by Hecate and tiled over 2¹⁴ slots |
| Fhelipe | `fhelipe_graph.py` | tensorfhe app: power-of-two padding with masking of the padded regions |

The only framework changes outside `utils/models/` are:

* `BenchSpec.architecture`;
* the routing of `load_weights`, `generate_inputs` and `load_reference` to the shared
  models;
* the driver setting `module.SPEC` before importing an entry file;
* Fhelipe's driver passing the variant to its app subprocesses (`FHE_BENCH_VARIANT`);
* the Concrete ML driver taking its calibration shape from the spec.

## 2. Support matrix

`✓` implemented, `~` partial, `✗` unsupported (reason in section 4).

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
| | **implemented (of 28)** | 22 | 27 | 19 | 25 | 27 | 20 | 10 | 9 |

Concrete ML runs on its own TFHE track. Every architecture spec except `bootstrap` now
lists `tfhe` among its schemes, with `min_precision_bits_by_scheme: {tfhe: 4}`.

## 3. Per-compiler notes

* **Orion.**
  * The builders follow `orion/models/*.py`: the ResNet BasicBlock with its 1×1 conv + BN
    shortcut, AlexNet with SiLU, MobileNet-v1, LeNet with BN, and the Tiny-ImageNet and
    ImageNet stems.
  * HELR and the RNN use `on.Extract` slices. 1-D concatenations are a constant
    selection followed by Add.
  * `bootstrap` is a module that forces one `x.bootstrap()`. Orion is the only front end
    that can request a lone bootstrapping.
* **HEIR.**
  * Everything except the lone bootstrap is emitted, including transformers.
  * Concatenations, token permutations, RoPE's rotate-half and mean pooling are
    plaintext matrix products. This is the only way to stay within the linalg ops HEIR
    lowers.
  * The generated MLIR is large: about 1.1 GB for YOLOv1 and 755 MB for Swin-T.
    `heir-opt` parses every file, but whether the CKKS pipeline finishes on these sizes
    is untested.
* **ANT-ACE and HElayers.**
  * Both use one ONNX exporter with different operator policies.
  * ANT-ACE keeps full constant tensors.
  * HElayers uses scalar constants, because its constant tensors made MobileNet-v2 610 MB
    (9.3 MB with scalars).
  * Global average pooling is a full-map AveragePool for HElayers, which rejects
    GlobalAveragePool.
* **Fhelipe.**
  * Every value is padded to power-of-two dimensions. The padded region is masked (one
    plaintext product) before any convolution, pool or reduction reads it.
  * Transformers use replicate/sum.
  * Pools with no padding are sums of shifts, because `avg_pool2d` zeroes border taps.
* **EVA and Hecate.**
  * Both get the same single-ciphertext vector lowering. Neither has bootstrapping, so
    only networks whose depth fits the modulus chain are implemented. EVA's largest
    chain is taken as about 20 levels; the public SEAL runtime under Hecate has 13.
  * Values must fit in 2¹⁵ slots for EVA and 2¹⁴ for Hecate.
* **Concrete ML.**
  * The same torch module for every network. Post-training quantization and the bit
    width are chosen by the driver.
  * Large networks (YOLO, Swin, ViT, MobileNet-v2 at 224) will likely exceed Concrete's
    accumulator limits or the memory available. They are kept as implemented so that the
    failure is recorded.

## 4. Benchmarks a compiler does not support, and why

Unsupported here means that the compiler's front end cannot express the benchmark
without changing the compiler. These configurations write an `unsupported` record in
milliseconds.

**Orion** (6)

* `matmul_ct_ct`: `orion.nn` has no module for an encrypted × encrypted matrix product.
  Its experimental Einsum cannot take sliced inputs.
* `logreg_training`: needs encrypted × encrypted matrix products and transposes.
* `bert_tiny_encoder`, `llama_block`, `vit_tiny_mnist`, `swin_tiny_cifar10`: `orion.nn`
  has none of the following:
  * a rowwise (per-token) Linear;
  * LayerNorm or RMSNorm;
  * softmax;
  * a ciphertext × ciphertext matrix product.

**HEIR** (1)

* `bootstrap`: bootstrapping is placed by the pipeline. A lone bootstrap cannot be
  requested from linalg input.

**ANT-ACE** and **HElayers** (8 each; ANT-ACE's `dot_product` is also partial)

* `matmul_ct_ct`, `logreg_training`: their ONNX importers have no encrypted × encrypted
  MatMul (nor Transpose).
* `bert_tiny_encoder`, `llama_block`, `vit_tiny_mnist`, `swin_tiny_cifar10`: no rowwise
  Linear, LayerNorm, softmax or encrypted × encrypted MatMul.
* `rnn_imdb`: no Slice or Split operator. Expressing the 200 timesteps with constant
  selection matrices would need about 2.6 GB of constants.
* `bootstrap`: a lone bootstrapping cannot be requested through an ONNX model.
* ANT-ACE `dot_product` (partial, unchanged from iteration 2): expressed as a Gemm with a
  zero bias.

**Fhelipe** (3)

* `vit_tiny_mnist`: patch-to-token needs a reshape of an encrypted tensor, which
  tensorfhe does not provide.
* `swin_tiny_cifar10`: window partitioning needs reshapes and token permutations of
  encrypted tensors.
* `bootstrap`: Fhelipe places bootstrapping itself.

**Concrete ML** (1)

* `bootstrap`: a CKKS bootstrapping kernel has no TFHE counterpart; every TFHE table
  lookup bootstraps.

**EVA** (18) and **Hecate** (19): no bootstrapping, one ciphertext

| Reason | Benchmarks |
|---|---|
| Too many slots for one ciphertext (EVA 2¹⁵, Hecate 2¹⁴) | `alexnet_cifar10`, `vgg16_cifar10`, `resnet18_cifar10` (2¹⁶); `mobilenet_v1_tinyimagenet`, `logreg_training` (2¹⁸); `mobilenet_v2_fashion_mnist` (2²¹); `yolov1_resnet34`, `vit_tiny_mnist` (2²²); `swin_tiny_cifar10` (2²³); `bert_tiny_encoder` (2²⁰); `llama_block` (2¹⁶) |
| Multiplicative depth beyond the chain (EVA ~20, Hecate 13) | `squeezenet_cifar10` (~23), `helrm_criteo` (~79), `resnet20_cifar10` (~363), `resnet32_cifar100` (~591), `rnn_imdb` (~1002); Hecate also `relu_approx` (18) |
| Linear map too large (over 16 M nonzero diagonal entries) | `lola_cifar10` (the 10×10 convolution) |
| No bootstrapping | `bootstrap` |

## 5. Validity checks done (plaintext only)

No FHE compilation or encrypted run was done. The checks below compare each translation
with the shared NumPy reference on the benchmark inputs, or check that the emitted
program is well formed.

| Check | Result |
|---|---|
| Reference and calibration, all 26 architecture specs | finite outputs; cache about 1.8 GB (YOLO takes 13 s) |
| Exact rewrites (fold BN, merge concat convs, expand groups, pools → convs) | max diff ≤ 6e-13 on 13 specs |
| Torch module (Concrete ML), all 26 | matches in float32 (≤ 2.6e-4) |
| Orion network in cleartext (`orion.nn` without encryption), 20 specs | matches (≤ 1.7e-4) |
| ONNX for ANT-ACE and HElayers, run with onnxruntime | matches (≤ 3.7e-4) on 17 specs; YOLOv1 not exported in the check (size) |
| HElayers operator probe with the pinned wheel | every operator used is accepted |
| HEIR MLIR parsed by the pinned `heir-opt` | 25 of 25 parse; no numerical check |
| Vector lowering (EVA, Hecate) with a NumPy slot simulator | exact on every spec that fits |
| Fhelipe app replayed on tensorfhe `TorchInput` | matches (≤ 4e-13) on 20 specs; `lola_cifar10` ran out of memory in the checker; `mobilenet_v2` and `yolov1` not checked |
| Every entry file imported by its driver's loader, in its compiler's environment | 144 of 144 load |
| Unit tests (`pytest`), including `tests/test_models.py` | 118 pass |

## 6. What to watch for on the HPC

* **Memory.**
  * HEIR on YOLOv1 and Swin: the MLIR alone is about 1 GB.
  * Fhelipe and ANT-ACE on `lola_cifar10`, VGG-16 and YOLOv1.
  * Concrete ML on anything 224×224.
  * Request the high-memory nodes for these, or expect `failed`/`timeout` records.
* **Parameter feasibility.** Fixed profiles (P-small, P-boot-A/B) will be infeasible for
  many network/compiler pairs. This is recorded per configuration as an outcome, not a
  bug.
* **Unverified paths:**
  * ANT-ACE and HElayers on YOLOv1 (ONNX not checked);
  * Fhelipe on MobileNet-v2 and YOLOv1;
  * HEIR numerics on every network.
