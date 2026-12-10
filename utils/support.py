"""Per-compiler support matrix (compilers/<name>/support.yaml)."""

from __future__ import annotations

from enum import Enum
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field


class Support(str, Enum):
    SUPPORTED = "supported"
    PARTIAL = "partial"
    UNSUPPORTED = "unsupported"
    PLANNED = "planned"


class SupportEntry(BaseModel):
    model_config = ConfigDict(extra="forbid")

    status: Support
    reason: str | None = None
    implementation: str | None = None
    upstream_example: str | None = None
    verified: bool = False


class SupportMatrix(BaseModel):
    model_config = ConfigDict(extra="forbid")

    compiler: str
    default: SupportEntry = Field(
        default_factory=lambda: SupportEntry(status=Support.PLANNED, reason="not implemented yet")
    )
    benchmarks: dict[str, SupportEntry] = Field(default_factory=dict)

    def lookup(self, bench_id: str) -> SupportEntry:
        return self.benchmarks.get(bench_id, self.default)

    def runnable(self, bench_id: str) -> bool:
        return self.lookup(bench_id).status in (Support.SUPPORTED, Support.PARTIAL)


def load_support(path: Path) -> SupportMatrix:
    with path.open() as fh:
        return SupportMatrix.model_validate(yaml.safe_load(fh))
