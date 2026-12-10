"""tiny_mlp as linalg MLIR for HEIR (16 -> 8 -> 4, x^2 activation).

Layer style follows tests/Examples/common/matvec_512x784.mlir at the pinned commit.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mlir_utils import Builder, tensor_type  # noqa: E402

FUNC_NAME = "tiny_mlp"
INPUT_SHAPE = (16,)
MIN_SLOT_COUNT = 16


def emit_mlir(weights: dict[str, np.ndarray]) -> str:
    b = Builder()
    h = b.dense("%x", weights["fc1.weight"], weights["fc1.bias"])
    h = b.square(h, 8)
    y = b.dense(h, weights["fc2.weight"], weights["fc2.bias"])
    return b.function(FUNC_NAME, INPUT_SHAPE, y, tensor_type((4,)))
