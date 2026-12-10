"""dot_product for Concrete ML: a bias-free 8 -> 1 linear layer."""

from __future__ import annotations

import numpy as np
import torch


class DotProduct(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.w = torch.nn.Linear(8, 1, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w(x)


def build(weights: dict[str, np.ndarray]) -> DotProduct:
    model = DotProduct()
    weight = torch.tensor(weights["w.weight"], dtype=torch.float32).reshape(1, 8)
    model.load_state_dict({"w.weight": weight})
    return model.eval()


def to_input(sample: np.ndarray) -> np.ndarray:
    return np.asarray(sample, dtype=np.float32).reshape(1, 8)
