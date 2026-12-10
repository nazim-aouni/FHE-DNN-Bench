"""tiny_mlp in Orion's PyTorch front end (16 -> 8 -> 4, x^2 activation).

Structure follows orion/models/mlp.py at the pinned commit; weights come from
the shared spec, never from training here.
"""

from __future__ import annotations

import numpy as np
import orion.nn as on
import torch


class TinyMLP(on.Module):
    def __init__(self) -> None:
        super().__init__()
        self.fc1 = on.Linear(16, 8)
        self.act1 = on.Quad()
        self.fc2 = on.Linear(8, 4)

    def forward(self, x):
        return self.fc2(self.act1(self.fc1(x)))


def _load(net: on.Module, state: dict[str, torch.Tensor]) -> None:
    # Orion modules may register extra buffers, so check our keys explicitly.
    missing, unexpected = net.load_state_dict(state, strict=False)
    if unexpected or any(k in missing for k in state):
        raise KeyError(f"weight mismatch: missing={missing}, unexpected={unexpected}")


def build(weights: dict[str, np.ndarray]) -> TinyMLP:
    net = TinyMLP()
    state = {k: torch.tensor(v, dtype=torch.float32) for k, v in weights.items()}
    _load(net, state)
    net.eval()
    return net


def to_input(sample: np.ndarray) -> torch.Tensor:
    return torch.tensor(sample, dtype=torch.float32).reshape(1, 16)
