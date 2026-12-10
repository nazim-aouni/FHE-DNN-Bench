"""Compiler registry (compilers/registry.yaml) and driver loading."""

from __future__ import annotations

import importlib.util
from enum import Enum
from functools import cache
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field

from fhe_dnn_bench import REPO_ROOT
from fhe_dnn_bench.driver_base import DriverBase

REGISTRY_PATH = REPO_ROOT / "compilers" / "registry.yaml"


class CompilerType(str, Enum):
    NN = "nn-compiler"
    GENERAL = "general-compiler"
    HANDWRITTEN = "handwritten"


class EntryStatus(str, Enum):
    ACTIVE = "active"
    UNVERIFIED = "unverified"
    BROKEN = "broken"


class CompilerEntry(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = Field(pattern=r"^[a-z0-9_]+$")
    display_name: str
    type: CompilerType
    repo_url: str
    commit: str = Field(pattern=r"^[0-9a-f]{40}$")
    commit_date: str | None = None
    paper: str | None = None
    schemes: list[str]
    backends: list[str]
    frontend: str
    supports_fixed_params: bool | str
    supports_auto_params: bool
    gpu: bool
    license: str
    status: EntryStatus
    status_reason: str | None = None
    notes: str | None = None


class Candidate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    type: CompilerType
    repo_url: str | None = None
    head_commit: str | None = None
    status: str
    reason: str


class Registry(BaseModel):
    model_config = ConfigDict(extra="forbid")

    compilers: list[CompilerEntry]
    deferred: list[Candidate] = Field(default_factory=list)
    excluded: list[Candidate] = Field(default_factory=list)

    def get(self, name: str) -> CompilerEntry:
        for entry in self.compilers:
            if entry.name == name:
                return entry
        raise KeyError(f"unknown compiler '{name}' (known: {self.names()})")

    def names(self) -> list[str]:
        return [c.name for c in self.compilers]


@cache
def load_registry(path: Path = REGISTRY_PATH) -> Registry:
    with path.open() as fh:
        return Registry.model_validate(yaml.safe_load(fh))


def load_driver_class(name: str, root: Path = REPO_ROOT / "compilers") -> type[DriverBase]:
    """Import compilers/<name>/driver.py by path and return its `Driver` class."""
    path = root / name / "driver.py"
    if not path.is_file():
        raise FileNotFoundError(f"no driver at {path}")
    spec = importlib.util.spec_from_file_location(f"fhe_dnn_bench_drivers.{name}", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    driver_cls = getattr(module, "Driver", None)
    if driver_cls is None or not issubclass(driver_cls, DriverBase):
        raise TypeError(f"{path} must define `Driver(DriverBase)`")
    if driver_cls.name != name:
        raise ValueError(f"{path}: Driver.name='{driver_cls.name}' does not match folder '{name}'")
    return driver_cls
