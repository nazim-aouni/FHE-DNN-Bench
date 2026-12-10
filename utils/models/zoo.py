"""Architectures of every benchmark, as model graphs.

Each builder follows the upstream model named in the spec's `sources` (mostly Orion's
`orion/models/*.py`), with the deviations noted in the spec. A spec selects its builder
with `architecture: {builder: <name>, ...fixed arguments}`; variant values are passed
as keyword arguments on top.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Callable
from typing import Any

from fhe_dnn_bench.models import activations as acts
from fhe_dnn_bench.models.ir import POLY_ACTS, Graph

BUILDERS: dict[str, Callable[..., Graph]] = {}

#: Variant spellings used in the specs, mapped to activation kinds.
ACTIVATION_ALIASES = {
    "square": "square",
    "relu": "relu",
    "relu_composite": "relu",
    "composite_minimax": "relu",
    "silu": "silu",
    "sigmoid": "sigmoid",
    "gelu": "gelu",
    "tanh": "tanh",
    # A low-degree trained polynomial is a square-like quadratic in the fixed-model track.
    "poly_trained_low_degree": "square",
}


def builder(name: str):
    def register(fn: Callable[..., Graph]) -> Callable[..., Graph]:
        BUILDERS[name] = fn
        return fn

    return register


def act(g: Graph, name: str, x: str, kind: str, **attrs: Any) -> str:
    kind = ACTIVATION_ALIASES.get(kind, kind)
    if kind in POLY_ACTS and kind != "poly":
        attrs.setdefault("degree", acts.DEFAULT_POLY_DEGREE)
    if kind == "relu":
        attrs.setdefault("iterations", acts.DEFAULT_RELU_ITERATIONS)
    return g.add(name, "act", x, kind=kind, **attrs)


def conv_bn(
    g: Graph,
    name: str,
    x: str,
    cin: int,
    cout: int,
    k: int,
    s: int = 1,
    p: int = 0,
    groups: int = 1,
    bias: bool = False,
    bn: bool = True,
) -> str:
    y = g.add(
        f"{name}",
        "conv2d",
        x,
        in_channels=cin,
        out_channels=cout,
        kernel=k,
        stride=s,
        padding=p,
        groups=groups,
        bias=bias,
    )
    if bn:
        y = g.add(f"{name}_bn", "batchnorm", y, channels=cout)
    return y


# -- smoke and kernels -------------------------------------------------------------


@builder("layers")
def from_layers(layers: list[dict[str, Any]], input_shape: tuple[int, ...], name: str) -> Graph:
    """The tiny smoke specs, whose layer lists are complete (dense, square, dot)."""
    g = Graph(name, tuple(input_shape))
    x = g.input_name
    for idx, layer in enumerate(layers):
        lname = layer.get("name") or f"layer{idx}"
        if layer["op"] == "dense":
            x = g.add(
                lname,
                "dense",
                x,
                in_features=layer["in"],
                out_features=layer["out"],
                bias=layer.get("bias", True),
            )
        elif layer["op"] == "square":
            x = act(g, lname, x, "square")
        elif layer["op"] == "dot":
            x = g.add(lname, "dot", x, size=layer["size"])
        else:
            raise ValueError(f"layers builder: unsupported op {layer['op']}")
    return g


@builder("conv2d_kernel")
def conv2d_kernel(shape: str) -> Graph:
    """One 3x3 convolution, stride 1, same padding; shape is Cin x Cout x H (ANT-ACE's set)."""
    cin, cout, hw = (int(v) for v in shape.split("x"))
    g = Graph(f"conv2d_{shape}", (cin, hw, hw))
    g.add(
        "conv",
        "conv2d",
        g.input_name,
        in_channels=cin,
        out_channels=cout,
        kernel=3,
        padding=1,
        bias=True,
    )
    return g


@builder("matvec_kernel")
def matvec_kernel(shape: str) -> Graph:
    """Plaintext (rows x cols) matrix times an encrypted vector, no bias."""
    rows, cols = (int(v) for v in shape.split("x"))
    g = Graph(f"matvec_{shape}", (cols,))
    g.add("fc", "dense", g.input_name, in_features=cols, out_features=rows, bias=False)
    return g


@builder("matmul_kernel")
def matmul_kernel(size: int) -> Graph:
    """Encrypted (n x n) times encrypted (n x n); both operands arrive stacked as (2n, n)."""
    g = Graph(f"matmul_{size}", (2 * size, size))
    a = g.add("a", "slice", g.input_name, dim=0, start=0, stop=size)
    b = g.add("b", "slice", g.input_name, dim=0, start=size, stop=2 * size)
    g.add("matmul", "matmul", (a, b))
    return g


@builder("activation_kernel")
def activation_kernel(function: str, size: int = 1024) -> Graph:
    g = Graph(f"act_{function}", (size,))
    act(g, "act", g.input_name, function)
    return g


@builder("bootstrap_kernel")
def bootstrap_kernel(size: int) -> Graph:
    g = Graph("bootstrap", (size,))
    g.add("bootstrap", "bootstrap", g.input_name)
    return g


# -- MLP and LeNet / LoLa ------------------------------------------------------------


@builder("mlp")
def mlp(
    width: int = 128,
    activation: str = "square",
    in_features: int = 784,
    num_classes: int = 10,
    input_shape=(1, 28, 28),
) -> Graph:
    """orion/models/mlp.py: 784-128-128-10 with BatchNorm1d and Quad."""
    g = Graph("mlp", tuple(input_shape))
    x = g.add("flatten", "flatten", g.input_name)
    x = g.add("fc1", "dense", x, in_features=in_features, out_features=width)
    x = g.add("bn1", "batchnorm", x, channels=width)
    x = act(g, "act1", x, activation)
    x = g.add("fc2", "dense", x, in_features=width, out_features=width)
    x = g.add("bn2", "batchnorm", x, channels=width)
    x = act(g, "act2", x, activation)
    g.add("fc3", "dense", x, in_features=width, out_features=num_classes)
    return g


@builder("lenet5")
def lenet5(activation: str = "square", num_classes: int = 10) -> Graph:
    """orion/models/lenet.py."""
    g = Graph("lenet5", (1, 28, 28))
    x = conv_bn(g, "conv1", g.input_name, 1, 32, 5, 2, 2, bias=True)
    x = act(g, "act1", x, activation)
    x = conv_bn(g, "conv2", x, 32, 64, 5, 2, 2, bias=True)
    x = act(g, "act2", x, activation)
    x = g.add("flatten", "flatten", x)
    x = g.add("fc1", "dense", x, in_features=7 * 7 * 64, out_features=512)
    x = g.add("bn3", "batchnorm", x, channels=512)
    x = act(g, "act3", x, activation)
    g.add("fc2", "dense", x, in_features=512, out_features=num_classes)
    return g


@builder("lola_mnist")
def lola_mnist() -> Graph:
    """Fhelipe's LoLa MNIST: conv 5x5/2 (5 channels, pad 1), x^2, 845-100, x^2, 100-10."""
    g = Graph("lola_mnist", (1, 28, 28))
    x = g.add(
        "conv", "conv2d", g.input_name, in_channels=1, out_channels=5, kernel=5, stride=2, padding=1
    )
    x = act(g, "square1", x, "square")
    x = g.add("flatten", "flatten", x)
    x = g.add("fc1", "dense", x, in_features=845, out_features=100)
    x = act(g, "square2", x, "square")
    g.add("fc2", "dense", x, in_features=100, out_features=10)
    return g


@builder("lola_cifar10")
def lola_cifar10() -> Graph:
    """Fhelipe's LoLa CIFAR: conv 8x8/2 (83, pad 1), x^2, conv 10x10/2 (112, pad 4), x^2, fc."""
    g = Graph("lola_cifar10", (3, 32, 32))
    x = g.add(
        "conv1",
        "conv2d",
        g.input_name,
        in_channels=3,
        out_channels=83,
        kernel=8,
        stride=2,
        padding=1,
    )
    x = act(g, "square1", x, "square")
    x = g.add(
        "conv2", "conv2d", x, in_channels=83, out_channels=112, kernel=10, stride=2, padding=4
    )
    x = act(g, "square2", x, "square")
    x = g.add("flatten", "flatten", x)
    g.add("fc", "dense", x, in_features=112 * 7 * 7, out_features=10)
    return g


# -- AlexNet, VGG ----------------------------------------------------------------------


@builder("alexnet")
def alexnet(activation: str = "silu", num_classes: int = 10) -> Graph:
    """orion/models/alexnet.py: conv-BN-SiLU blocks, AvgPool, 4096-wide classifier."""
    g = Graph("alexnet", (3, 32, 32))
    x, cin = g.input_name, 3
    for idx, item in enumerate([64, "M", 192, "M", 384, 256, 256, "A"], start=1):
        if item == "M":
            x = g.add(f"pool{idx}", "avgpool", x, kernel=2, stride=2)
        elif item == "A":
            # AdaptiveAvgPool2d((2, 2)) on an 8x8 map.
            size = g.shape_of(x)[1] // 2
            x = g.add(f"pool{idx}", "avgpool", x, kernel=size, stride=size)
        else:
            x = conv_bn(g, f"features{idx}", x, cin, item, 3, 1, 1)
            x = act(g, f"act{idx}", x, activation)
            cin = item
    x = g.add("flatten", "flatten", x)
    for i, (n_in, n_out) in enumerate([(1024, 4096), (4096, 4096)], start=1):
        x = g.add(f"fc{i}", "dense", x, in_features=n_in, out_features=n_out)
        x = g.add(f"fc{i}_bn", "batchnorm", x, channels=n_out)
        x = act(g, f"fc{i}_act", x, activation)
    g.add("classifier", "dense", x, in_features=4096, out_features=num_classes)
    return g


VGG_CONFIGS = {
    "VGG11": [64, "M", 128, "M", 256, 256, "M", 512, 512, "M", 512, 512, "M"],
    "VGG13": [64, 64, "M", 128, 128, "M", 256, 256, "M", 512, 512, "M", 512, 512, "M"],
    "VGG16": [
        64,
        64,
        "M",
        128,
        128,
        "M",
        256,
        256,
        256,
        "M",
        512,
        512,
        512,
        "M",
        512,
        512,
        512,
        "M",
    ],
    "VGG19": [
        64,
        64,
        "M",
        128,
        128,
        "M",
        256,
        256,
        256,
        256,
        "M",
        512,
        512,
        512,
        512,
        "M",
        512,
        512,
        512,
        512,
        "M",
    ],
}


@builder("vgg")
def vgg(config: str = "VGG16", activation: str = "relu", num_classes: int = 10) -> Graph:
    """orion/models/vgg.py: conv3x3-BN-ReLU, AvgPool in place of MaxPool."""
    g = Graph(config.lower(), (3, 32, 32))
    x, cin = g.input_name, 3
    for idx, item in enumerate(VGG_CONFIGS[config], start=1):
        if item == "M":
            x = g.add(f"pool{idx}", "avgpool", x, kernel=2, stride=2)
        else:
            x = conv_bn(g, f"conv{idx}", x, cin, item, 3, 1, 1, bias=True)
            x = act(g, f"act{idx}", x, activation)
            cin = item
    x = g.add("flatten", "flatten", x)
    g.add("classifier", "dense", x, in_features=512, out_features=num_classes)
    return g


# -- ResNets ------------------------------------------------------------------------------


def _basic_block(
    g: Graph, name: str, x: str, cin: int, cout: int, stride: int, activation: str
) -> str:
    """orion/models/resnet.py BasicBlock: 1x1 conv + BN shortcut when the shape changes."""
    y = conv_bn(g, f"{name}.conv1", x, cin, cout, 3, stride, 1)
    y = act(g, f"{name}.act1", y, activation)
    y = conv_bn(g, f"{name}.conv2", y, cout, cout, 3, 1, 1)
    shortcut = x
    if stride != 1 or cin != cout:
        shortcut = conv_bn(g, f"{name}.shortcut", x, cin, cout, 1, stride, 0)
    y = g.add(f"{name}.add", "add", (y, shortcut))
    return act(g, f"{name}.act2", y, activation)


def _resnet(
    g: Graph,
    blocks: list[int],
    channels: list[int],
    stem: dict[str, int],
    pool: bool,
    activation: str,
    num_classes: int,
) -> Graph:
    x = conv_bn(
        g, "conv1", g.input_name, g.input_shape[0], channels[0], stem["k"], stem["s"], stem["p"]
    )
    x = act(g, "act", x, activation)
    if pool:
        x = g.add("pool", "avgpool", x, kernel=3, stride=2, padding=1)
    cin = channels[0]
    for stage, (n, cout) in enumerate(zip(blocks, channels, strict=True), start=1):
        for b in range(n):
            stride = 2 if stage > 1 and b == 0 else 1
            x = _basic_block(g, f"layer{stage}.{b}", x, cin, cout, stride, activation)
            cin = cout
    x = g.add("avgpool", "global_avgpool", x)
    x = g.add("flatten", "flatten", x)
    g.add("linear", "dense", x, in_features=cin, out_features=num_classes)
    return g


@builder("resnet_cifar")
def resnet_cifar(
    depth: int = 20, width: float = 1, activation: str = "relu", num_classes: int = 10
) -> Graph:
    """CIFAR ResNet-(6n+2): three stages of n basic blocks, 16/32/64 channels x width."""
    if (depth - 2) % 6:
        raise ValueError(f"depth {depth} is not 6n + 2")
    n = (depth - 2) // 6
    channels = [max(1, int(c * width)) for c in (16, 32, 64)]
    g = Graph(f"resnet{depth}", (3, 32, 32))
    return _resnet(g, [n] * 3, channels, {"k": 3, "s": 1, "p": 1}, False, activation, num_classes)


@builder("resnet_imagenet")
def resnet_imagenet(
    blocks: list[int], resolution: int = 32, activation: str = "relu", num_classes: int = 10
) -> Graph:
    """ResNet-18/34 with orion's stems: 32 -> CIFAR, 64 -> Tiny-ImageNet, else ImageNet."""
    if resolution <= 32:
        stem, pool = {"k": 3, "s": 1, "p": 1}, False
    elif resolution <= 64:
        stem, pool = {"k": 7, "s": 1, "p": 3}, False
    else:
        stem, pool = {"k": 7, "s": 2, "p": 3}, True
    depth = 2 + 2 * sum(blocks)
    g = Graph(f"resnet{depth}", (3, resolution, resolution))
    return _resnet(g, list(blocks), [64, 128, 256, 512], stem, pool, activation, num_classes)


# -- MobileNets, SqueezeNet ---------------------------------------------------------------


@builder("mobilenet_v1")
def mobilenet_v1(activation: str = "silu", num_classes: int = 200, resolution: int = 64) -> Graph:
    """orion/models/mobilenet.py: depthwise-separable blocks with BN and SiLU."""
    g = Graph("mobilenet_v1", (3, resolution, resolution))
    x = conv_bn(g, "conv1", g.input_name, 3, 32, 3, 1, 1)
    x = act(g, "act", x, activation)
    cin = 32
    cfg = [64, (128, 2), 128, (256, 2), 256, (512, 2), 512, 512, 512, 512, 512, (1024, 2), 1024]
    for i, item in enumerate(cfg):
        cout, stride = (item, 1) if isinstance(item, int) else item
        x = conv_bn(g, f"layers.{i}.conv1", x, cin, cin, 3, stride, 1, groups=cin)
        x = act(g, f"layers.{i}.act1", x, activation)
        x = conv_bn(g, f"layers.{i}.conv2", x, cin, cout, 1)
        x = act(g, f"layers.{i}.act2", x, activation)
        cin = cout
    x = g.add("avgpool", "global_avgpool", x)
    x = g.add("flatten", "flatten", x)
    g.add("linear", "dense", x, in_features=1024, out_features=num_classes)
    return g


@builder("mobilenet_v2")
def mobilenet_v2(
    activation: str = "relu", num_classes: int = 10, resolution: int = 224, in_channels: int = 3
) -> Graph:
    """torchvision-style MobileNetV2 (width 1.0, expansion 6); ReLU6 is a ReLU here."""
    g = Graph("mobilenet_v2", (in_channels, resolution, resolution))
    x = conv_bn(g, "features.0", g.input_name, in_channels, 32, 3, 2, 1)
    x = act(g, "features.0_act", x, activation)
    cin, idx = 32, 0
    for t, c, n, s in [
        (1, 16, 1, 1),
        (6, 24, 2, 2),
        (6, 32, 3, 2),
        (6, 64, 4, 2),
        (6, 96, 3, 1),
        (6, 160, 3, 2),
        (6, 320, 1, 1),
    ]:
        for i in range(n):
            idx += 1
            stride = s if i == 0 else 1
            name, hidden, inp = f"features.{idx}", cin * t, x
            y = x
            if t != 1:
                y = conv_bn(g, f"{name}.expand", y, cin, hidden, 1)
                y = act(g, f"{name}.expand_act", y, activation)
            y = conv_bn(g, f"{name}.dw", y, hidden, hidden, 3, stride, 1, groups=hidden)
            y = act(g, f"{name}.dw_act", y, activation)
            y = conv_bn(g, f"{name}.project", y, hidden, c, 1)
            if stride == 1 and cin == c:
                y = g.add(f"{name}.add", "add", (y, inp))
            x, cin = y, c
    x = conv_bn(g, "features.18", x, cin, 1280, 1)
    x = act(g, "features.18_act", x, activation)
    x = g.add("avgpool", "global_avgpool", x)
    x = g.add("flatten", "flatten", x)
    g.add("classifier", "dense", x, in_features=1280, out_features=num_classes)
    return g


@builder("squeezenet")
def squeezenet(num_classes: int = 10) -> Graph:
    """Fhelipe's SqueezeNet (CIFAR); HerPN2d is BatchNorm followed by x^2 here."""
    g = Graph("squeezenet", (3, 32, 32))
    x = conv_bn(g, "conv1", g.input_name, 3, 64, 3, 2, 1)

    def fire(name: str, x: str, cin: int, squeeze: int, cout: int, stride: int = 1) -> str:
        s = conv_bn(g, f"{name}.squeeze", x, cin, squeeze, 1)
        s = act(g, f"{name}.squeeze_act", s, "square")
        e1 = g.add(
            f"{name}.expand1",
            "conv2d",
            s,
            in_channels=squeeze,
            out_channels=cout // 2,
            kernel=1,
            stride=stride,
            padding=0,
            bias=False,
        )
        e3 = g.add(
            f"{name}.expand3",
            "conv2d",
            s,
            in_channels=squeeze,
            out_channels=cout // 2,
            kernel=3,
            stride=stride,
            padding=1,
            bias=False,
        )
        y = g.add(f"{name}.concat", "concat", (e1, e3), dim=0)
        y = g.add(f"{name}.bn", "batchnorm", y, channels=cout)
        return act(g, f"{name}.act", y, "square")

    x = fire("fire1", x, 64, 16, 128)
    x = fire("fire2", x, 128, 16, 128)
    x = fire("fire3", x, 128, 32, 256, stride=2)
    x = fire("fire4", x, 256, 32, 256)
    x = conv_bn(g, "conv_out", x, 256, num_classes, 1)
    x = g.add("avgpool", "global_avgpool", x)
    g.add("flatten", "flatten", x)
    return g


@builder("yolov1")
def yolov1(activation: str = "silu", num_bboxes: int = 2, num_classes: int = 20) -> Graph:
    """orion/models/yolo.py: ResNet-34 backbone at 448x448, conv head, 7x7x30 output."""
    g = Graph("yolov1_resnet34", (3, 448, 448))
    # Backbone (orion ResNet34, ImageNet stem) without its pooling and classifier.
    x = conv_bn(g, "backbone.conv1", g.input_name, 3, 64, 7, 2, 3)
    x = act(g, "backbone.act", x, "relu")
    x = g.add("backbone.pool", "avgpool", x, kernel=3, stride=2, padding=1)
    cin = 64
    stages = zip([3, 4, 6, 3], [64, 128, 256, 512], strict=True)
    for stage, (n, cout) in enumerate(stages, start=1):
        for b in range(n):
            stride = 2 if stage > 1 and b == 0 else 1
            x = _basic_block(g, f"backbone.layer{stage}.{b}", x, cin, cout, stride, "relu")
            cin = cout
    for i, stride in enumerate([1, 2, 1, 1]):
        x = g.add(
            f"conv_layers.{i}",
            "conv2d",
            x,
            in_channels=512,
            out_channels=512,
            kernel=3,
            stride=stride,
            padding=1,
        )
        x = act(g, f"conv_layers.{i}_act", x, activation)
    x = g.add("flatten", "flatten", x)
    x = g.add("fc1", "dense", x, in_features=7 * 7 * 512, out_features=4096)
    x = act(g, "fc1_act", x, activation)
    g.add("fc2", "dense", x, in_features=4096, out_features=7 * 7 * (5 * num_bboxes + num_classes))
    return g


# -- general ML -------------------------------------------------------------------------


@builder("helrm")
def helrm(
    num_dense: int = 4, vocab_sizes=(4, 3, 2), hidden_dim: int = 2, activation: str = "relu"
) -> Graph:
    """orion/models/helrm.py: bottom MLP on dense features, one-hot embeddings as a matrix
    product, concatenation, top MLP (Orion's run_helrm.py sizes)."""
    sparse = sum(vocab_sizes)
    g = Graph("helrm", (num_dense + sparse,))
    d = g.add("dense_in", "slice", g.input_name, dim=0, start=0, stop=num_dense)
    d = g.add("bot_l.0", "dense", d, in_features=num_dense, out_features=3)
    d = act(g, "bot_l.1", d, activation)
    d = g.add("bot_l.2", "dense", d, in_features=3, out_features=hidden_dim)
    d = act(g, "bot_l.3", d, activation)
    s = g.add("sparse_in", "slice", g.input_name, dim=0, start=num_dense, stop=num_dense + sparse)
    s = g.add(
        "embs",
        "dense",
        s,
        in_features=sparse,
        out_features=hidden_dim * len(vocab_sizes),
        bias=False,
    )
    x = g.add("interact", "concat", (d, s), dim=0)
    width = hidden_dim * (1 + len(vocab_sizes))
    x = g.add("top_l.0", "dense", x, in_features=width, out_features=4)
    x = act(g, "top_l.1", x, activation)
    x = g.add("top_l.2", "dense", x, in_features=4, out_features=2)
    x = act(g, "top_l.3", x, activation)
    g.add("top_l.4", "dense", x, in_features=2, out_features=1)
    return g


def nesterov_etas(iterations: int) -> list[float]:
    """fheapps/logreg/shared.py train_eta."""
    eta, a0, a1 = [], 0.0, 0.0
    for _ in range(iterations):
        a0 = a1
        a1 = (1 + (1 + 4 * a0**2) ** 0.5) / 2
        eta.append((1 - a0) / a1)
    return eta


@builder("logreg")
def logreg(
    iterations: int = 32,
    batch: int = 1024,
    features: int = 197,
    coefficients=(0.5, -0.0843, 0.0, 0.0002),
    lr: float = 1.0,
) -> Graph:
    """Fhelipe's encrypted logistic-regression training (Nesterov GD, cubic sigmoid).

    The input is the label-signed design matrix Z (batch x features); the same batch is
    used at every iteration. The output is the trained weight vector v as (features, 1).
    Iteration 0 starts from v = w = 0, where Z v = 0 and sigma(0) = c_0, so its gradient
    needs no ciphertext product with v.
    """
    g = Graph("logreg", (batch, features))
    z = g.input_name
    zt = g.add("zt", "transpose", z)
    gamma = lr / batch
    v = w = None
    for it, eta in enumerate(nesterov_etas(iterations)):
        if v is None:
            # delta = gamma * Z^T sigma(0) = gamma * c_0 * Z^T 1 (column sums).
            ones = g.add(
                f"it{it}.ones",
                "scale",
                g.add(f"it{it}.col", "slice", z, dim=1, start=0, stop=1),
                factor=0.0,
                offset=1.0,
            )
            delta = g.add(f"it{it}.delta", "matmul", (zt, ones))
            w_n = g.add(f"it{it}.w", "scale", delta, factor=gamma * coefficients[0])
            v = g.add(f"it{it}.v", "scale", w_n, factor=1 - eta)
            w = w_n
            continue
        m = g.add(f"it{it}.m", "matmul", (z, v))
        s = act(g, f"it{it}.sigmoid", m, "poly", coefficients=list(coefficients), degree=3)
        delta = g.add(f"it{it}.delta", "matmul", (zt, s))
        delta = g.add(f"it{it}.delta_scaled", "scale", delta, factor=gamma)
        w_n = g.add(f"it{it}.w", "add", (v, delta))
        a = g.add(f"it{it}.w_eta", "scale", w_n, factor=1 - eta)
        b = g.add(f"it{it}.wprev_eta", "scale", w, factor=eta)
        v = g.add(f"it{it}.v", "add", (a, b))
        w = w_n
    return g


@builder("rnn")
def rnn(review_len: int = 200, embedding: int = 128, hidden: int = 128) -> Graph:
    """Fhelipe's IMDB Elman RNN with its cubic tanh; the embedding is done by the client."""
    g = Graph("rnn_imdb", (review_len, embedding))
    tanh = [0.0, 0.249476365628036, 0.0, -0.00163574303018748]
    h = None
    for t in range(review_len):
        xt = g.add(f"x{t}", "slice", g.input_name, dim=0, start=t, stop=t + 1)
        xt = g.add(f"x{t}_flat", "flatten", xt)
        pre = g.add(f"ih{t}", "dense", xt, in_features=embedding, out_features=hidden)
        if h is not None:
            hh = g.add(f"hh{t}", "dense", h, in_features=hidden, out_features=hidden, bias=False)
            pre = g.add(f"pre{t}", "add", (pre, hh))
        h = act(g, f"h{t}", pre, "poly", coefficients=tanh, degree=3)
    g.add("linear", "dense", h, in_features=hidden, out_features=1)
    return g


# -- transformers -------------------------------------------------------------------------


def _attention(
    g: Graph,
    name: str,
    x: str,
    dim: int,
    heads: int,
    mask: dict | None = None,
    rope: bool = False,
    bias: bool = True,
) -> str:
    """Multi-head self-attention on (..., S, dim) with fixed-model softmax.

    mask: attributes of an `add_mask` node applied to the scaled scores (causal or
    shifted-window regions); rope: rotary position embedding on queries and keys.
    """
    dh = dim // heads
    q = g.add(f"{name}.query", "seq_dense", x, in_features=dim, out_features=dim, bias=bias)
    k = g.add(f"{name}.key", "seq_dense", x, in_features=dim, out_features=dim, bias=bias)
    v = g.add(f"{name}.value", "seq_dense", x, in_features=dim, out_features=dim, bias=bias)
    if rope:
        q = g.add(f"{name}.q_rope", "rope", q, head_dim=dh)
        k = g.add(f"{name}.k_rope", "rope", k, head_dim=dh)
    nd = len(g.shape_of(x)) - 1
    outs = []
    for h in range(heads):
        qh = g.add(f"{name}.q{h}", "slice", q, dim=nd, start=h * dh, stop=(h + 1) * dh)
        kh = g.add(f"{name}.k{h}", "slice", k, dim=nd, start=h * dh, stop=(h + 1) * dh)
        vh = g.add(f"{name}.v{h}", "slice", v, dim=nd, start=h * dh, stop=(h + 1) * dh)
        kt = g.add(f"{name}.kt{h}", "transpose", kh)
        sc = g.add(f"{name}.scores{h}", "matmul", (qh, kt))
        sc = g.add(f"{name}.scaled{h}", "scale", sc, factor=1.0 / math.sqrt(dh))
        if mask is not None:
            sc = g.add(f"{name}.masked{h}", "add_mask", sc, **mask)
        p = g.add(f"{name}.softmax{h}", "softmax", sc)
        outs.append(g.add(f"{name}.ctx{h}", "matmul", (p, vh)))
    ctx = outs[0] if heads == 1 else g.add(f"{name}.concat", "concat", tuple(outs), dim=nd)
    return g.add(f"{name}.output", "seq_dense", ctx, in_features=dim, out_features=dim, bias=bias)


def _encoder_layer(
    g: Graph, name: str, x: str, dim: int, heads: int, ffn: int, pre_norm: bool
) -> str:
    """BERT (post-norm) or ViT (pre-norm) encoder layer with GELU."""
    if pre_norm:
        h = g.add(f"{name}.ln1", "layernorm", x)
        h = g.add(f"{name}.res1", "add", (x, _attention(g, f"{name}.attn", h, dim, heads)))
        f = g.add(f"{name}.ln2", "layernorm", h)
        f = g.add(f"{name}.ffn1", "seq_dense", f, in_features=dim, out_features=ffn)
        f = act(g, f"{name}.gelu", f, "gelu")
        f = g.add(f"{name}.ffn2", "seq_dense", f, in_features=ffn, out_features=dim)
        return g.add(f"{name}.res2", "add", (h, f))
    h = g.add(f"{name}.res1", "add", (x, _attention(g, f"{name}.attn", x, dim, heads)))
    h = g.add(f"{name}.ln1", "layernorm", h)
    f = g.add(f"{name}.ffn1", "seq_dense", h, in_features=dim, out_features=ffn)
    f = act(g, f"{name}.gelu", f, "gelu")
    f = g.add(f"{name}.ffn2", "seq_dense", f, in_features=ffn, out_features=dim)
    f = g.add(f"{name}.res2", "add", (h, f))
    return g.add(f"{name}.ln2", "layernorm", f)


@builder("bert_encoder")
def bert_encoder(
    seq_len: int = 128, hidden: int = 128, heads: int = 2, ffn: int = 512, layers: int = 1
) -> Graph:
    """BERT-tiny encoder layer(s) (hidden 128, 2 heads, FFN 512) on client-side embeddings."""
    g = Graph("bert_tiny", (seq_len, hidden))
    x = g.input_name
    for i in range(layers):
        x = _encoder_layer(g, f"layer{i}", x, hidden, heads, ffn, pre_norm=False)
    return g


@builder("vit")
def vit(
    resolution: int = 224,
    patch: int = 16,
    hidden: int = 192,
    heads: int = 3,
    ffn: int = 768,
    layers: int = 12,
    in_channels: int = 3,
    num_classes: int = 10,
) -> Graph:
    """ViT (abidlabs/mnist-vit-tiny-1min sizes) with mean pooling in place of the CLS token."""
    g = Graph("vit_tiny", (in_channels, resolution, resolution))
    tokens = (resolution // patch) ** 2
    x = g.add(
        "patch_embed",
        "conv2d",
        g.input_name,
        in_channels=in_channels,
        out_channels=hidden,
        kernel=patch,
        stride=patch,
        padding=0,
    )
    x = g.add("tokens_t", "reshape", x, shape=(hidden, tokens))
    x = g.add("tokens", "transpose", x)
    x = g.add("pos_embed", "add_param", x)
    for i in range(layers):
        x = _encoder_layer(g, f"layer{i}", x, hidden, heads, ffn, pre_norm=True)
    x = g.add("ln_f", "layernorm", x)
    x = g.add("pool", "mean_tokens", x)
    g.add("head", "dense", x, in_features=hidden, out_features=num_classes)
    return g


def _window_order(res: int, window: int, shift: int) -> list[int]:
    """Token indices after a cyclic shift by -shift, grouped window by window."""
    order = []
    for wi in range(res // window):
        for wj in range(res // window):
            for i in range(window):
                for j in range(window):
                    r = (wi * window + i + shift) % res
                    c = (wj * window + j + shift) % res
                    order.append(r * res + c)
    return order


def _window_regions(res: int, window: int, shift: int, order: list[int]) -> list[list[int]]:
    """Region id of every token of every window, for the shifted-window mask (Swin)."""
    region = [[0] * res for _ in range(res)]
    bounds = [(0, res - window), (res - window, res - shift), (res - shift, res)]
    for cnt, ((h0, h1), (w0, w1)) in enumerate(itertools.product(bounds, bounds)):
        for i in range(h0, h1):
            for j in range(w0, w1):
                region[i][j] = cnt
    flat = [region[t // res][t % res] for t in order]
    ws = window * window
    return [flat[w * ws : (w + 1) * ws] for w in range(len(order) // ws)]


@builder("swin")
def swin(
    resolution: int = 224,
    patch: int = 4,
    dim: int = 96,
    depths=(2, 2, 6, 2),
    heads=(3, 6, 12, 24),
    window: int = 7,
    num_classes: int = 10,
) -> Graph:
    """Swin-T: patch embedding, (shifted-)window attention blocks, patch merging.

    Windows are a fixed token permutation followed by a reshape to (windows, 49, C), so
    attention runs per window; the shifted-window mask is a constant added to the scores
    (-100 across regions, as in Swin). Relative position bias is omitted.
    """
    g = Graph("swin_tiny", (3, resolution, resolution))
    res = resolution // patch
    x = g.add(
        "patch_embed",
        "conv2d",
        g.input_name,
        in_channels=3,
        out_channels=dim,
        kernel=patch,
        stride=patch,
        padding=0,
    )
    x = g.add("tokens_t", "reshape", x, shape=(dim, res * res))
    x = g.add("tokens", "transpose", x)
    x = g.add("patch_norm", "layernorm", x)
    c = dim
    for stage, (depth, nh) in enumerate(zip(depths, heads, strict=True)):
        win = min(window, res)
        for b in range(depth):
            name = f"stage{stage}.{b}"
            shift = win // 2 if (b % 2 == 1 and res > win) else 0
            order = _window_order(res, win, shift)
            inverse = [0] * len(order)
            for pos, t in enumerate(order):
                inverse[t] = pos
            nw, ws = (res // win) ** 2, win * win
            h = g.add(f"{name}.ln1", "layernorm", x)
            h = g.add(f"{name}.partition", "gather_rows", h, indices=order)
            h = g.add(f"{name}.windows", "reshape", h, shape=(nw, ws, c))
            mask = (
                {"kind": "regions", "regions": _window_regions(res, win, shift, order)}
                if shift
                else None
            )
            h = _attention(g, f"{name}.attn", h, c, nh, mask=mask)
            h = g.add(f"{name}.merge_windows", "reshape", h, shape=(res * res, c))
            h = g.add(f"{name}.unpartition", "gather_rows", h, indices=inverse)
            x = g.add(f"{name}.res1", "add", (x, h))
            f = g.add(f"{name}.ln2", "layernorm", x)
            f = g.add(f"{name}.mlp1", "seq_dense", f, in_features=c, out_features=4 * c)
            f = act(g, f"{name}.gelu", f, "gelu")
            f = g.add(f"{name}.mlp2", "seq_dense", f, in_features=4 * c, out_features=c)
            x = g.add(f"{name}.res2", "add", (x, f))
        if stage < len(depths) - 1:
            # Patch merging: concatenate the 2x2 neighbours, LayerNorm, 4C -> 2C.
            parts = []
            for di, dj in [(0, 0), (1, 0), (0, 1), (1, 1)]:
                idx = [
                    (2 * i + di) * res + (2 * j + dj)
                    for i in range(res // 2)
                    for j in range(res // 2)
                ]
                parts.append(g.add(f"merge{stage}.{di}{dj}", "gather_rows", x, indices=idx))
            x = g.add(f"merge{stage}.concat", "concat", tuple(parts), dim=1)
            x = g.add(f"merge{stage}.norm", "layernorm", x)
            x = g.add(
                f"merge{stage}.reduction",
                "seq_dense",
                x,
                in_features=4 * c,
                out_features=2 * c,
                bias=False,
            )
            res, c = res // 2, 2 * c
    x = g.add("norm", "layernorm", x)
    x = g.add("pool", "mean_tokens", x)
    g.add("head", "dense", x, in_features=c, out_features=num_classes)
    return g


@builder("llama_block")
def llama_block(
    seq_len: int = 32, dim: int = 256, heads: int = 4, ffn: int = 688, layers: int = 1
) -> Graph:
    """LLaMA decoder block(s): RMSNorm, causal attention with RoPE (no biases), SwiGLU MLP."""
    g = Graph("llama_block", (seq_len, dim))
    x = g.input_name
    for i in range(layers):
        name = f"layer{i}"
        h = g.add(f"{name}.attention_norm", "rmsnorm", x)
        h = _attention(
            g, f"{name}.attn", h, dim, heads, mask={"kind": "causal"}, rope=True, bias=False
        )
        x = g.add(f"{name}.res1", "add", (x, h))
        f = g.add(f"{name}.ffn_norm", "rmsnorm", x)
        gate = g.add(f"{name}.w1", "seq_dense", f, in_features=dim, out_features=ffn, bias=False)
        gate = act(g, f"{name}.silu", gate, "silu")
        up = g.add(f"{name}.w3", "seq_dense", f, in_features=dim, out_features=ffn, bias=False)
        f = g.add(f"{name}.swiglu", "mul", (gate, up))
        f = g.add(f"{name}.w2", "seq_dense", f, in_features=ffn, out_features=dim, bias=False)
        x = g.add(f"{name}.res2", "add", (x, f))
    return g
