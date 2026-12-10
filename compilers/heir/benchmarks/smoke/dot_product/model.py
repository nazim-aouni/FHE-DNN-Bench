"""dot_product as linalg MLIR for HEIR; mirrors tests/Examples/common/dot_product_8f.mlir
with the second operand as a plaintext constant."""

from __future__ import annotations

import numpy as np

FUNC_NAME = "dot_product"
INPUT_SHAPE = (8,)
MIN_SLOT_COUNT = 8


def emit_mlir(weights: dict[str, np.ndarray]) -> str:
    w = np.asarray(weights["w.weight"], dtype=np.float32)
    values = ", ".join(f"{float(v):.9e}" for v in w)
    return f"""func.func @{FUNC_NAME}(%x: tensor<8xf32> {{secret.secret}}) -> f32 {{
    %w = arith.constant dense<[{values}]> : tensor<8xf32>
    %zero = arith.constant dense<0.000000e+00> : tensor<f32>
    %0 = linalg.dot ins(%x, %w : tensor<8xf32>, tensor<8xf32>) outs(%zero : tensor<f32>) -> tensor<f32>
    %1 = tensor.extract %0[] : tensor<f32>
    return %1 : f32
}}
"""
