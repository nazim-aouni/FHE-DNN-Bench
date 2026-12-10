"""Common interface every compiler driver implements.

    compile(bench_spec, params_mode, params_profile | None, backend) -> Artifact
    run(artifact, inputs, threads) -> RawRun
    capabilities() -> Capabilities

Drivers translate between the harness and one compiler's native tool chain.
They must not compute metrics themselves; they return raw observations.
"""

from __future__ import annotations

import importlib.util
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from types import ModuleType
from typing import Any, ClassVar

import numpy as np

from fhe_dnn_bench import REPO_ROOT
from fhe_dnn_bench.metrics.keys import KeyInventory
from fhe_dnn_bench.metrics.opcounts import OpCounts
from fhe_dnn_bench.params import CKKSParams, ParamProfile
from fhe_dnn_bench.spec import BenchSpec
from fhe_dnn_bench.status import UnsupportedError
from fhe_dnn_bench.support import SupportMatrix, load_support


class ParamsMode(str, Enum):
    AUTO = "auto"
    FIXED = "fixed"


@dataclass(frozen=True)
class Capabilities:
    backends: tuple[str, ...]
    params_modes: tuple[ParamsMode, ...]
    schemes: tuple[str, ...] = ("ckks",)
    gpu: bool = False
    dynamic_op_counts: bool = False
    static_op_counts: bool = False
    batch_packing: bool = False

    def as_dict(self) -> dict[str, Any]:
        return {
            "backends": list(self.backends),
            "params_modes": [m.value for m in self.params_modes],
            "schemes": list(self.schemes),
            "gpu": self.gpu,
            "dynamic_op_counts": self.dynamic_op_counts,
            "static_op_counts": self.static_op_counts,
            "batch_packing": self.batch_packing,
        }


@dataclass
class Artifact:
    """Output of compilation: everything `run` needs, plus compile-time observations."""

    compiler: str
    benchmark: str
    backend: str
    params_mode: ParamsMode
    profile: str | None
    workdir: Path
    params: CKKSParams | None = None
    compile_s: float | None = None
    compile_peak_ram_mib: float | None = None
    static_ops: OpCounts | None = None
    rot_keys: int | None = None
    levels_after_bts: int | None = None
    backend_version: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    handle: Any = None  # in-process objects (e.g. a compiled model); never serialized


@dataclass
class RawRun:
    """Raw observations from one encrypted inference over all inputs."""

    outputs: np.ndarray
    timings: dict[str, float]
    dynamic_ops: OpCounts | None = None
    keys: KeyInventory | None = None
    key_bytes: int | None = None  # measured size of generated keys; preferred over the formula
    peak_ram_mib: float | None = None
    plaintext_weights_bytes: int | None = None
    ct_in_bytes: int | None = None
    ct_out_bytes: int | None = None
    samples_per_batch: int = 1
    log: str = ""

    REQUIRED_TIMINGS: ClassVar[tuple[str, ...]] = ("eval_s",)

    def __post_init__(self) -> None:
        missing = [k for k in self.REQUIRED_TIMINGS if k not in self.timings]
        if missing:
            raise ValueError(f"RawRun is missing timings: {missing}")


class DriverBase(ABC):
    """Base class for compilers/<name>/driver.py."""

    #: Registry name; must match the folder under compilers/.
    name: ClassVar[str]

    def __init__(
        self,
        workdir: Path | None = None,
        src_dir: Path | None = None,
        timeout_s: float = 3600.0,
    ) -> None:
        self.root = REPO_ROOT / "compilers" / self.name
        self.src_dir = src_dir or self.root / "src"
        self.workdir = workdir or REPO_ROOT / "results" / "work" / self.name
        self.timeout_s = timeout_s
        self._support: SupportMatrix | None = None

    # --- interface ---------------------------------------------------------

    @abstractmethod
    def capabilities(self) -> Capabilities: ...

    @abstractmethod
    def compile(
        self,
        bench_spec: BenchSpec,
        params_mode: ParamsMode,
        params_profile: ParamProfile | None,
        backend: str,
    ) -> Artifact: ...

    @abstractmethod
    def run(self, artifact: Artifact, inputs: np.ndarray, threads: int) -> RawRun: ...

    def microbenchmark(
        self, params: CKKSParams, backend: str, repeats: int
    ) -> dict[str, list[float]]:
        """Per-op wall times (seconds) on this driver's backend. Optional."""
        raise UnsupportedError(f"{self.name}: no microbenchmark support")

    # --- shared helpers ----------------------------------------------------

    def scheme_for(self, spec: BenchSpec) -> str:
        """The scheme this driver runs `spec` with (first capability the spec allows)."""
        for scheme in self.capabilities().schemes:
            if scheme in spec.schemes:
                return scheme
        raise UnsupportedError(f"{self.name}: no common scheme with {spec.id}")

    @property
    def support(self) -> SupportMatrix:
        if self._support is None:
            self._support = load_support(self.root / "support.yaml")
        return self._support

    def implementation_dir(self, spec: BenchSpec) -> Path:
        return self.root / "benchmarks" / spec.category.value / spec.id

    def load_implementation(self, spec: BenchSpec, filename: str = "model.py") -> ModuleType:
        """Import the native implementation of `spec` (raises UnsupportedError if missing)."""
        path = self.implementation_dir(spec) / filename
        if not path.is_file():
            raise UnsupportedError(f"{self.name}: no implementation at {path}")
        module_spec = importlib.util.spec_from_file_location(f"{self.name}_bench_{spec.id}", path)
        if module_spec is None or module_spec.loader is None:
            raise UnsupportedError(f"{self.name}: cannot import {path}")
        module = importlib.util.module_from_spec(module_spec)
        # Generic implementations read the spec (and its variant) at import time.
        module.SPEC = spec
        module_spec.loader.exec_module(module)
        return module

    def artifact_dir(self, spec: BenchSpec, tag: str) -> Path:
        path = self.workdir / spec.id / tag
        path.mkdir(parents=True, exist_ok=True)
        return path

    def validate_request(
        self,
        spec: BenchSpec,
        params_mode: ParamsMode,
        params_profile: ParamProfile | None,
        backend: str,
    ) -> None:
        """Raise UnsupportedError instead of failing later inside the tool chain."""
        caps = self.capabilities()
        if backend not in caps.backends:
            raise UnsupportedError(f"{self.name}: backend '{backend}' not in {list(caps.backends)}")
        if params_mode not in caps.params_modes:
            raise UnsupportedError(f"{self.name}: params mode '{params_mode.value}' not supported")
        if params_mode is ParamsMode.FIXED and params_profile is None:
            raise UnsupportedError("fixed params mode requires a parameter profile")
        if not set(spec.schemes) & set(caps.schemes):
            raise UnsupportedError(
                f"{self.name}: none of the spec's schemes {spec.schemes} is supported"
            )
        entry = self.support.lookup(spec.id)
        if not self.support.runnable(spec.id):
            raise UnsupportedError(
                f"{self.name}: {spec.id} is {entry.status.value}: {entry.reason}"
            )
