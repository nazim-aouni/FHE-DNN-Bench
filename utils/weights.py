"""Shared weights and inputs: deterministic generation, download and integrity checks.

Small benchmarks use a pure-Python SplitMix64 stream so that weights are
bit-identical across NumPy versions and platforms. Large benchmarks reference
an external file pinned by sha256. Weights are never committed to git.
"""

from __future__ import annotations

import hashlib
import math
import shutil
import urllib.request
from pathlib import Path

import numpy as np

from fhe_dnn_bench import REPO_ROOT
from fhe_dnn_bench.spec import BenchSpec

DATA_DIR = REPO_ROOT / "data"
_MASK64 = (1 << 64) - 1


def splitmix64(seed: int, count: int) -> list[int]:
    state = seed & _MASK64
    out = []
    for _ in range(count):
        state = (state + 0x9E3779B97F4A7C15) & _MASK64
        z = state
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & _MASK64
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & _MASK64
        out.append(z ^ (z >> 31))
    return out


_GAMMA = np.uint64(0x9E3779B97F4A7C15)
_M1 = np.uint64(0xBF58476D1CE4E5B9)
_M2 = np.uint64(0x94D049BB133111EB)
_CHUNK = 1 << 22


def _splitmix64_array(seed: int, start: int, count: int) -> np.ndarray:
    """Values start..start+count-1 of the stream, vectorized (uint64 arithmetic wraps)."""
    idx = np.arange(start + 1, start + count + 1, dtype=np.uint64)
    with np.errstate(over="ignore"):
        z = np.uint64(seed & _MASK64) + idx * _GAMMA
        z = (z ^ (z >> np.uint64(30))) * _M1
        z = (z ^ (z >> np.uint64(27))) * _M2
    return z ^ (z >> np.uint64(31))


def uniform(seed: int, shape: tuple[int, ...], low: float = -1.0, high: float = 1.0) -> np.ndarray:
    n = math.prod(shape)
    unit = np.empty(n, dtype=np.float64)
    for start in range(0, n, _CHUNK):
        count = min(_CHUNK, n - start)
        # Top 53 bits give an exactly representable float64 in [0, 1).
        bits = _splitmix64_array(seed, start, count) >> np.uint64(11)
        unit[start : start + count] = bits.astype(np.float64) * (1.0 / (1 << 53))
    return (low + (high - low) * unit).reshape(shape)


def content_sha256(arrays: dict[str, np.ndarray]) -> str:
    """Hash of names, shapes and little-endian float64 values, independent of file format."""
    digest = hashlib.sha256()
    for name in sorted(arrays):
        arr = np.ascontiguousarray(arrays[name], dtype="<f8")
        digest.update(name.encode())
        digest.update(repr(arr.shape).encode())
        digest.update(arr.tobytes())
    return digest.hexdigest()


def file_sha256(path: Path, chunk: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while block := fh.read(chunk):
            digest.update(block)
    return digest.hexdigest()


def _parametric_layers(spec: BenchSpec) -> list[tuple[str, tuple[int, ...]]]:
    """(name, shape) of every trainable tensor declared in the spec's layer list."""
    shapes: list[tuple[str, tuple[int, ...]]] = []
    for idx, layer in enumerate(spec.layers):
        extra = layer.model_extra or {}
        name = layer.name or f"layer{idx}"
        if layer.op == "dense":
            shapes.append((f"{name}.weight", (extra["out"], extra["in"])))
            if extra.get("bias", True):
                shapes.append((f"{name}.bias", (extra["out"],)))
        elif layer.op == "dot":
            shapes.append((f"{name}.weight", (extra["size"],)))
    return shapes


def generate_weights(spec: BenchSpec) -> dict[str, np.ndarray]:
    gen = spec.weights_generator
    if gen is None:
        raise ValueError(f"{spec.id}: no weights_generator declared")
    arrays: dict[str, np.ndarray] = {}
    for offset, (name, shape) in enumerate(_parametric_layers(spec)):
        fan_in = shape[-1] if len(shape) > 1 else shape[0]
        bound = 1.0 / math.sqrt(fan_in) if gen.scale == "fan_in" else float(gen.scale)
        arrays[name] = uniform(gen.seed + offset, shape, -bound, bound)
    return arrays


def input_shape(spec: BenchSpec) -> tuple[int, ...]:
    """Shape of one input sample at the spec's (variant-merged) base point."""
    if spec.architecture is not None:
        from fhe_dnn_bench.models import build_graph

        return tuple(build_graph(spec).input_shape)
    return tuple(spec.input_shape)


def generate_inputs(spec: BenchSpec) -> np.ndarray:
    if spec.torch_model is not None:
        from fhe_dnn_bench.models import orion_native

        return orion_native.load_cached(spec)["inputs"]
    if spec.architecture is not None:
        from fhe_dnn_bench.models import model_inputs

        return model_inputs(spec)
    gen = spec.inputs_generator
    if gen is None:
        raise ValueError(f"{spec.id}: no inputs_generator declared")
    return uniform(gen.seed, (gen.count, *spec.input_shape), gen.low, gen.high)


def download(url: str, dest: Path, sha256: str) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    with urllib.request.urlopen(url, timeout=120) as resp, tmp.open("wb") as fh:
        shutil.copyfileobj(resp, fh)
    actual = file_sha256(tmp)
    if actual != sha256:
        tmp.unlink(missing_ok=True)
        raise ValueError(f"sha256 mismatch for {url}: expected {sha256}, got {actual}")
    tmp.replace(dest)
    return dest


def load_weights(spec: BenchSpec, cache: Path = DATA_DIR / "weights") -> dict[str, np.ndarray]:
    """Return the shared weights for `spec`, verifying their hash.

    Specs with an `architecture` get the model-graph parameters (seeded weights plus
    calibrated BatchNorm statistics, activation bounds and coefficients).
    """
    if spec.torch_model is not None:
        # Orion Table 2 networks: the spec's own weights (trained, or torchvision's) with
        # Orion's activation polynomials, as converted by models/orion_graph.py.
        from fhe_dnn_bench.models import orion_graph

        return orion_graph.load(spec)[1]
    if spec.architecture is not None and spec.weights_generator is not None:
        from fhe_dnn_bench.models import model_params

        return model_params(spec)
    if spec.weights_generator is not None:
        arrays = generate_weights(spec)
        if spec.weights_sha256 and content_sha256(arrays) != spec.weights_sha256:
            raise ValueError(f"{spec.id}: generated weights do not match weights_sha256")
        return arrays
    if not spec.weights_url or not spec.weights_sha256:
        raise FileNotFoundError(f"{spec.id}: weights not published yet (status={spec.status})")
    path = cache / f"{spec.id}.npz"
    if not path.exists() or file_sha256(path) != spec.weights_sha256:
        download(spec.weights_url, path, spec.weights_sha256)
    with np.load(path) as npz:
        return {k: npz[k] for k in npz.files}


def save_npz(arrays: dict[str, np.ndarray], path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **arrays)
    return path
