"""tiny_mlp as a plain torch module for Concrete ML (16 -> 8 -> 4, x^2 activation).

Concrete ML quantizes the float model during compilation (post-training quantization).
"""

from __future__ import annotations

import numpy as np
import torch


class TinyMLP(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.fc1 = torch.nn.Linear(16, 8)
        self.fc2 = torch.nn.Linear(8, 4)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.fc1(x)
        return self.fc2(h * h)


def build(weights: dict[str, np.ndarray]) -> TinyMLP:
    model = TinyMLP()
    model.load_state_dict({k: torch.tensor(v, dtype=torch.float32) for k, v in weights.items()})
    return model.eval()


def to_input(sample: np.ndarray) -> np.ndarray:
    return np.asarray(sample, dtype=np.float32).reshape(1, 16)
