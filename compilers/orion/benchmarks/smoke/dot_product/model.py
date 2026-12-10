"""dot_product in Orion: a bias-free 8 -> 1 linear layer is a plaintext-weight dot product."""

from __future__ import annotations

import numpy as np
import orion.nn as on
import torch


class DotProduct(on.Module):
    def __init__(self) -> None:
        super().__init__()
        self.w = on.Linear(8, 1, bias=False)

    def forward(self, x):
        return self.w(x)


def _load(net: on.Module, state: dict[str, torch.Tensor]) -> None:
    # Orion modules may register extra buffers, so check our keys explicitly.
    missing, unexpected = net.load_state_dict(state, strict=False)
    if unexpected or any(k in missing for k in state):
        raise KeyError(f"weight mismatch: missing={missing}, unexpected={unexpected}")


def build(weights: dict[str, np.ndarray]) -> DotProduct:
    net = DotProduct()
    weight = torch.tensor(weights["w.weight"], dtype=torch.float32).reshape(1, 8)
    _load(net, {"w.weight": weight})
    net.eval()
    return net


def to_input(sample: np.ndarray) -> torch.Tensor:
    return torch.tensor(sample, dtype=torch.float32).reshape(1, 8)
