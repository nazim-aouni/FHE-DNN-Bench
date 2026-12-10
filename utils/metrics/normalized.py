"""Backend-independent cost: Σ op count × per-op cost on one reference library.

Per-op costs come from scripts/microbench.py and are stored per
(reference backend, parameter profile) in results/microbench/<backend>/<profile>.json.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from fhe_dnn_bench import REPO_ROOT

MICROBENCH_DIR = REPO_ROOT / "results" / "microbench"


@dataclass(frozen=True)
class NormalizedCost:
    seconds: float
    missing_ops: tuple[str, ...]
    reference: str

    @property
    def complete(self) -> bool:
        return not self.missing_ops


def normalized_cost(
    op_counts: Mapping[str, int], per_op_seconds: Mapping[str, float], reference: str = ""
) -> NormalizedCost:
    """Ops with a non-zero count but no measured cost are reported as missing."""
    total = 0.0
    missing = []
    for op, count in op_counts.items():
        if not count:
            continue
        cost = per_op_seconds.get(op)
        if cost is None:
            missing.append(op)
            continue
        total += count * cost
    return NormalizedCost(seconds=total, missing_ops=tuple(sorted(missing)), reference=reference)


def microbench_path(backend: str, profile: str, root: Path = MICROBENCH_DIR) -> Path:
    return root / backend / f"{profile}.json"


def load_per_op_costs(
    backend: str, profile: str, root: Path = MICROBENCH_DIR
) -> dict[str, float] | None:
    path = microbench_path(backend, profile, root)
    if not path.is_file():
        return None
    data = json.loads(path.read_text())
    return {k: float(v["median_s"]) for k, v in data["ops"].items()}
