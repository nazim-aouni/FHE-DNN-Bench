"""Plaintext reference evaluation for specs whose layers are fully declared.

Used to produce reference outputs for smoke and kernel benchmarks. Larger models
ship their reference logits as a pinned file instead.
"""

from __future__ import annotations

import numpy as np

from fhe_dnn_bench.spec import BenchSpec
from fhe_dnn_bench.weights import content_sha256, generate_inputs, load_weights

SUPPORTED_OPS = frozenset({"dense", "square", "dot", "poly"})


def forward(spec: BenchSpec, weights: dict[str, np.ndarray], x: np.ndarray) -> np.ndarray:
    """Evaluate one sample (shape == spec.input_shape) in float64."""
    y = np.asarray(x, dtype=np.float64).reshape(-1)
    for idx, layer in enumerate(spec.layers):
        name = layer.name or f"layer{idx}"
        extra = layer.model_extra or {}
        if layer.op == "dense":
            y = weights[f"{name}.weight"] @ y
            if extra.get("bias", True):
                y = y + weights[f"{name}.bias"]
        elif layer.op == "square":
            y = y * y
        elif layer.op == "poly":
            # Coefficients in increasing degree order.
            y = np.polynomial.polynomial.polyval(y, extra["coefficients"])
        elif layer.op == "dot":
            y = np.atleast_1d(weights[f"{name}.weight"] @ y)
        else:
            raise NotImplementedError(
                f"reference op '{layer.op}' (supported: {sorted(SUPPORTED_OPS)})"
            )
    return y


def reference_outputs(spec: BenchSpec) -> tuple[np.ndarray, np.ndarray]:
    """Return (inputs, outputs) for every generated input sample."""
    weights = load_weights(spec)
    inputs = generate_inputs(spec)
    outputs = np.stack([forward(spec, weights, x) for x in inputs])
    return inputs, outputs


def reference_sha256(spec: BenchSpec) -> str:
    _, outputs = reference_outputs(spec)
    return content_sha256({"outputs": outputs})
