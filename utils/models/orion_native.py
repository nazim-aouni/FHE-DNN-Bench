"""Networks taken as is from Orion's model zoo (``orion.models``), for Table 2 of its paper.

A spec with a ``torch_model`` entry names an Orion model class and the activation to
use in every activation layer:

* ``x2``: keep the model's own ``on.Quad`` layers (the MNIST networks);
* ``relu``: ``on.ReLU(degrees=[15, 15, 27])``, Orion's minimax composite (depth 14);
* ``silu``: ``on.SiLU(degree=127)``, a Chebyshev interpolant (depth 7).

Weights (``torch_model.weights``):

* ``{source: trained, train: {...}}``: trained in cleartext with Orion's own training
  loop (``orion.core.utils.train``) by ``scripts/train_table2.py``, on a GPU;
* ``{source: torchvision, name: ResNet34_Weights.IMAGENET1K_V1}``: torchvision's
  pretrained ImageNet weights, renamed to Orion's layer names (no fine-tuning);
* absent: PyTorch's default initialization under ``torch.manual_seed(seed)``, as in
  Orion's example scripts.

Declared weights live in ``data/weights/<spec id>.pt`` (or ``$FHE_BENCH_WEIGHTS``); a
spec that declares them refuses to run without the file, so an untrained network is
never benchmarked by mistake. The inputs are real test images (MNIST, CIFAR-10, Tiny
ImageNet) or a seeded synthetic image (ImageNet). The reference is the cleartext
network, before any FHE fitting: exact ReLU/SiLU, as in the paper's comparison.

Inputs, weights and reference outputs are cached in ``data/models`` so that every
compiler can later be given the same network; building them needs Orion and PyTorch.
"""

from __future__ import annotations

import hashlib
import json
import multiprocessing
import os
import socket
from pathlib import Path
from typing import Any

import numpy as np

from fhe_dnn_bench.spec import BenchSpec, DatasetInputs
from fhe_dnn_bench.weights import DATA_DIR

DATASETS_DIR = Path(os.environ.get("FHE_BENCH_DATASETS", DATA_DIR / "datasets"))
WEIGHTS_DIR = Path(os.environ.get("FHE_BENCH_WEIGHTS", DATA_DIR / "weights"))
CACHE_DIR = DATA_DIR / "models"
CACHE_VERSION = 2
WEIGHT_SOURCES = ("trained", "torchvision")

ACTIVATIONS = ("x2", "relu", "silu")
RELU_DEGREES = [15, 15, 27]
SILU_DEGREE = 127


# -- network ---------------------------------------------------------------------------


def _torch_model(spec: BenchSpec) -> dict[str, Any]:
    if not spec.torch_model:
        raise ValueError(f"{spec.id}: no torch_model entry")
    tm = spec.torch_model
    if tm.get("source", "orion") != "orion":
        raise ValueError(f"{spec.id}: only Orion's model zoo is supported")
    if tm.get("activation", "x2") not in ACTIVATIONS:
        raise ValueError(f"{spec.id}: activation must be one of {ACTIVATIONS}")
    return tm


def _inputs(spec: BenchSpec) -> DatasetInputs:
    gen = spec.inputs_generator
    if not isinstance(gen, DatasetInputs):
        raise ValueError(f"{spec.id}: torch_model specs need a dataset inputs_generator")
    return gen


def swap_activations(net: Any, activation: str) -> int:
    """Replace every ReLU/SiLU layer of `net` by the chosen approximation; returns the count."""
    import orion.nn as on

    if activation == "x2":
        return 0
    make = {
        "relu": lambda: on.ReLU(degrees=list(RELU_DEGREES)),
        "silu": lambda: on.SiLU(degree=SILU_DEGREE),
    }[activation]
    swapped = 0
    for module in list(net.modules()):
        for name, child in list(module.named_children()):
            if isinstance(child, (on.ReLU, on.SiLU)):
                setattr(module, name, make())
                swapped += 1
    return swapped


def build_network(
    spec: BenchSpec, state: dict[str, np.ndarray] | None = None, pretrained: bool = True
) -> Any:
    """The Orion network of `spec`, with its activation config and weights.

    `state` (e.g. from the cache) wins; otherwise the spec's declared weights file is
    loaded when `pretrained`; otherwise the seeded default initialization stays.
    """
    import orion.models as models
    import torch

    tm = _torch_model(spec)
    torch.manual_seed(_inputs(spec).seed)
    net = getattr(models, tm["model"])(**tm.get("args", {}))
    swap_activations(net, tm.get("activation", "x2"))
    if state is not None:
        tensors = {k: torch.from_numpy(np.asarray(v)) for k, v in state.items()}
        net.load_state_dict(tensors, strict=True)
    elif pretrained and weights_source(spec):
        net.load_state_dict(load_weights_file(spec)["state_dict"], strict=True)
    net.eval()
    return net


# -- weights ---------------------------------------------------------------------------


def weights_source(spec: BenchSpec) -> str | None:
    """'trained', 'torchvision' or None (seeded default initialization)."""
    w = (spec.torch_model or {}).get("weights")
    if not w:
        return None
    if w.get("source") not in WEIGHT_SOURCES:
        raise ValueError(f"{spec.id}: weights.source must be one of {WEIGHT_SOURCES}")
    return str(w["source"])


def weights_path(spec: BenchSpec) -> Path:
    return WEIGHTS_DIR / f"{spec.id}.pt"


def load_weights_file(spec: BenchSpec) -> dict[str, Any]:
    """{"state_dict": ..., "meta": {...}} as written by save_weights_file."""
    import torch

    path = weights_path(spec)
    if not path.exists():
        hint = (
            "train it first: Slurm scripts/submit_train_table2.sh"
            if weights_source(spec) == "trained"
            else "fetch it first: python scripts/train_table2.py --fetch-torchvision"
        )
        raise FileNotFoundError(f"{spec.id}: weights file {path} is missing; {hint}")
    return torch.load(path, map_location="cpu", weights_only=False)


def save_weights_file(spec: BenchSpec, state_dict: dict[str, Any], meta: dict[str, Any]) -> Path:
    """Write the weights atomically (CPU tensors), with where they came from."""
    import torch

    path = weights_path(spec)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.stem}.{os.getpid()}.{socket.gethostname()}.tmp")
    cpu = {k: v.detach().cpu() for k, v in state_dict.items()}
    torch.save({"state_dict": cpu, "meta": {"spec": spec.id, **meta}}, tmp)
    tmp.replace(path)
    return path


def weights_info(spec: BenchSpec) -> dict[str, Any]:
    """Provenance recorded with every result: source, file hash, training accuracy."""
    source = weights_source(spec)
    if source is None:
        return {"source": "init", "seed": _inputs(spec).seed}
    path = weights_path(spec)
    info: dict[str, Any] = {"source": source, "file": path.name}
    if path.exists():
        meta = load_weights_file(spec)["meta"]
        info["sha256"] = _file_sha256(path)[:16]
        info.update({k: meta[k] for k in ("accuracy_pct", "epochs", "name") if k in meta})
    return info


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def torchvision_to_orion(state: dict[str, Any]) -> dict[str, Any]:
    """Rename a torchvision ResNet state dict to Orion's layer names (shapes are equal)."""
    import re

    out = {}
    for k, v in state.items():
        k = re.sub(r"^layer(\d)\.", lambda m: f"layers.{int(m.group(1)) - 1}.", k)
        out[k.replace(".downsample.", ".shortcut.").replace("fc.", "linear.")] = v
    return out


def fetch_torchvision(spec: BenchSpec) -> Path:
    """Download torchvision's pretrained weights for `spec` and store them renamed."""
    import torch
    import torchvision

    name = spec.torch_model["weights"]["name"]  # e.g. ResNet34_Weights.IMAGENET1K_V1
    tv = torchvision.models.get_weight(name).get_state_dict(progress=False)
    net = build_network(spec, pretrained=False)
    ours = net.state_dict()
    renamed = torchvision_to_orion(tv)
    unknown = sorted(set(renamed) - set(ours))
    if unknown:
        raise ValueError(f"{spec.id}: torchvision keys with no Orion match: {unknown[:5]}")
    for k, v in renamed.items():
        if tuple(v.shape) != tuple(ours[k].shape):
            raise ValueError(f"{spec.id}: shape mismatch at {k}")
    # Orion-only entries (fixed average-pooling kernels) keep their own values.
    merged = {**ours, **{k: torch.as_tensor(v) for k, v in renamed.items()}}
    acc = torchvision.models.get_weight(name).meta.get("_metrics", {})
    top1 = acc.get("ImageNet-1K", {}).get("acc@1")
    meta = {"source": "torchvision", "name": name, "accuracy_pct": top1, "fine_tuned": False}
    return save_weights_file(spec, merged, meta)


# -- data ------------------------------------------------------------------------------


def _loaders(dataset: str, batch_size: int) -> tuple[Any, Any]:
    from orion.core import utils

    root = str(DATASETS_DIR)
    if dataset == "mnist":
        return utils.get_mnist_datasets(root, batch_size=batch_size)
    if dataset == "cifar10":
        return utils.get_cifar_datasets(root, batch_size=batch_size)
    if dataset == "tiny_imagenet":
        return utils.get_tiny_datasets(root, batch_size=batch_size)
    raise ValueError(f"no loader for dataset '{dataset}'")


def download_datasets(names: tuple[str, ...] = ("mnist", "cifar10", "tiny_imagenet")) -> None:
    """Download (once) the datasets the Table 2 specs use; run it on a node with internet."""
    DATASETS_DIR.mkdir(parents=True, exist_ok=True)
    for name in names:
        _loaders(name, batch_size=1)
        print(f"dataset {name}: ready in {DATASETS_DIR}", flush=True)


def test_inputs(spec: BenchSpec) -> np.ndarray:
    """The spec's evaluation inputs, shape (count, *input_shape)."""
    import torch

    gen = _inputs(spec)
    shape = tuple(spec.input_shape)
    if gen.dataset == "synthetic":
        torch.manual_seed(gen.seed)
        return torch.randn(gen.count, *shape).numpy().astype(np.float64)
    _, test = _loaders(gen.dataset, batch_size=1)
    samples = []
    for i, (x, _label) in enumerate(test):
        if i >= gen.index:
            samples.append(x.numpy().reshape(shape))
        if len(samples) == gen.count:
            break
    return np.stack(samples).astype(np.float64)


def fit_data(spec: BenchSpec, inputs: np.ndarray) -> Any:
    """What orion.fit sees: the training set or the evaluated inputs (per Orion's examples)."""
    import torch

    if (spec.torch_model or {}).get("fit", "input") == "train":
        # The loader's batch size must equal the scheme's (1): orion.fit raises it to
        # its own batch_size (128) internally, as in Orion's examples/run_lola.py.
        train, _ = _loaders(_inputs(spec).dataset, batch_size=1)
        return train
    return torch.tensor(inputs, dtype=torch.float32)


# -- statistics ------------------------------------------------------------------------


def count_macs(net: Any, x: Any) -> int:
    """Multiply-accumulates of the convolutions and linear layers for one sample."""
    import torch

    total = 0

    def hook(module: Any, _inp: Any, out: Any) -> None:
        nonlocal total
        w = getattr(module, "weight", None)
        if not isinstance(w, torch.Tensor) or not isinstance(out, torch.Tensor):
            return
        if w.dim() == 4:  # (Co, Ci/groups, kh, kw)
            total += out[0].numel() * w.shape[1] * w.shape[2] * w.shape[3]
        elif w.dim() == 2:  # (out, in)
            total += w.shape[0] * w.shape[1]

    leaves = [m for m in net.modules() if not list(m.children())]
    handles = [m.register_forward_hook(hook) for m in leaves]
    try:
        with torch.no_grad():
            net(x[:1])
    finally:
        for h in handles:
            h.remove()
    return int(total)


# -- cache -----------------------------------------------------------------------------


def _cache_key(spec: BenchSpec) -> str:
    payload = {
        "v": CACHE_VERSION,
        "model": spec.torch_model,
        # New weights (e.g. after training) give a new cache entry and new references.
        "weights": _file_sha256(weights_path(spec)) if weights_source(spec) else None,
        "inputs": spec.inputs_generator.model_dump() if spec.inputs_generator else None,
        "shape": spec.input_shape,
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:12]


def cache_path(spec: BenchSpec, cache: Path = CACHE_DIR) -> Path:
    return cache / f"{spec.id}-{_cache_key(spec)}.npz"


def _build_cache(spec: BenchSpec, cache: Path) -> None:
    import torch

    inputs = test_inputs(spec)
    net = build_network(spec)  # with the spec's declared weights, if any
    x = torch.tensor(inputs, dtype=torch.float32)
    with torch.no_grad():
        outputs = net(x).reshape(len(inputs), -1).numpy().astype(np.float64)
    state = {k: v.detach().numpy() for k, v in net.state_dict().items()}
    params = sum(p.numel() for p in net.parameters())
    arrays: dict[str, np.ndarray] = {
        "inputs": inputs,
        "outputs": outputs,
        "params_m": np.array(params / 1e6),
        "flops_m": np.array(count_macs(net, x) / 1e6),
    }
    arrays.update({f"w/{k}": v for k, v in state.items()})
    path = cache_path(spec, cache)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.stem}.{os.getpid()}.{socket.gethostname()}.tmp.npz")
    np.savez(tmp, **arrays)
    tmp.replace(path)


def ensure_cached(spec: BenchSpec, cache: Path = CACHE_DIR) -> Path:
    """Build the cache in a child process if missing (keeps the parent's peak RAM clean)."""
    if weights_source(spec) and not weights_path(spec).exists():
        load_weights_file(spec)  # raises with the hint
    path = cache_path(spec, cache)
    if path.exists():
        return path
    ctx = multiprocessing.get_context("spawn")
    child = ctx.Process(target=_build_cache, args=(spec, cache))
    child.start()
    child.join()
    if child.exitcode != 0:
        raise RuntimeError(f"{spec.id}: network/reference generation failed ({child.exitcode})")
    return path


def load_cached(spec: BenchSpec, cache: Path = CACHE_DIR) -> dict[str, Any]:
    """inputs, outputs, state (weights), params_m, flops_m."""
    with np.load(ensure_cached(spec, cache)) as npz:
        state = {k[2:]: npz[k] for k in npz.files if k.startswith("w/")}
        return {
            "inputs": npz["inputs"],
            "outputs": npz["outputs"],
            "state": state,
            "params_m": float(npz["params_m"]),
            "flops_m": float(npz["flops_m"]),
        }


def reference(spec: BenchSpec) -> tuple[np.ndarray, np.ndarray]:
    data = load_cached(spec)
    return data["inputs"], data["outputs"]


# -- implementation entry point (compilers/orion/benchmarks/orion_table2/<id>/model.py) --


def bind(spec: BenchSpec) -> tuple[Any, Any]:
    """(build, to_input) for the Orion driver: the cached network and an input adapter."""

    def build(_weights: Any = None) -> Any:
        return build_network(spec, load_cached(spec)["state"])

    def to_input(sample: np.ndarray) -> Any:
        import torch

        return torch.tensor(np.asarray(sample), dtype=torch.float32).reshape(1, *spec.input_shape)

    return build, to_input
