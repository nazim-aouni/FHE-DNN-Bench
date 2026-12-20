"""Result record: one JSON document per (benchmark, variant, compiler, params, backend, threads).

Field names follow the D3 record of the design document; quality, wall-clock and
footprint fields map onto the FHE.org Benchmarking Suite categories.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from fhe_dnn_bench.status import RunStatus

SCHEMA_VERSION = 3  # 2: rel_precision_bits, complete normalized cost; 3: mean_precision_bits


class Hardware(BaseModel):
    model_config = ConfigDict(extra="allow")

    cpu: str
    cores_physical: int | None = None
    cores_logical: int | None = None
    threads: int
    cpu_list: str | None = None
    governor: str | None = None
    turbo: str | None = None
    smt: str | None = None
    mem_total_mib: float | None = None
    kernel: str | None = None
    host: str | None = None


class ActualParams(BaseModel):
    model_config = ConfigDict(extra="allow")

    N: int | None = None
    log_n: int | None = None
    logQP: int | None = None  # noqa: N815 (name from the D3 record)
    log_q: list[int] | None = None
    log_p: list[int] | None = None
    L: int | None = None
    levels_after_bts: int | None = None
    dnum: int | None = None
    scale_bits: int | None = None
    h: int | None = None
    sec_bits: float | None = None
    sec_method: str | None = None
    sec_flagged: bool | None = None
    sec_verdict: str | None = None  # secure | insecure | unverified


class Latency(BaseModel):
    median: float
    iqr: float
    runs: int
    q1: float | None = None
    q3: float | None = None
    min: float | None = None
    max: float | None = None
    ci_low: float | None = None  # distribution-free CI of the median (see timing.median_ci)
    ci_high: float | None = None
    ci_coverage: float | None = None


class ClientCost(BaseModel):
    keygen_s: float | None = None
    encrypt_s: float | None = None
    decrypt_s: float | None = None
    ct_in_bytes: int | None = None
    ct_out_bytes: int | None = None


class Ops(BaseModel):
    model_config = ConfigDict(extra="allow")

    rot: int = 0
    ctct_mul: int = 0
    ptct_mul: int = 0
    scalar_mul: int = 0
    add: int = 0
    rescale: int = 0
    relin: int = 0
    ks: int = 0
    mod_drop: int = 0
    bts: int = 0
    pbs: int = 0


class RunRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: int = SCHEMA_VERSION
    run_id: str
    timestamp: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    benchmark: str
    category: str
    variant: dict[str, Any] = Field(default_factory=dict)
    track: str = "fixed-model"
    scheme: str = "ckks"

    compiler: str
    compiler_commit: str | None = None
    backend: str
    backend_version: str | None = None
    params_mode: str
    param_profile: str | None = None
    params: ActualParams = Field(default_factory=ActualParams)

    hw: Hardware
    threads: int

    status: RunStatus
    error: str | None = None

    compile_s: float | None = None
    compile_status: str | None = None
    latency_s: Latency | None = None
    samples_per_batch: int = 1
    amortized_s: float | None = None
    client: ClientCost = Field(default_factory=ClientCost)

    rot_keys: int | None = None
    key_mib: float | None = None
    peak_ram_mib: float | None = None
    plaintext_weights_mib: float | None = None

    ops: Ops | None = None
    ops_static: Ops | None = None
    ops_source: str | None = None
    ops_crosscheck: dict[str, Any] | None = None
    ops_per_layer: dict[str, dict[str, int]] | None = None
    levels_consumed: int | None = None
    normalized_cost_s: float | None = None
    normalized_reference: str | None = None
    normalized_missing_ops: list[str] | None = None

    precision_bits: float | None = None
    rel_precision_bits: float | None = None
    #: −log2(mean absolute error): the precision the Orion paper reports.
    mean_precision_bits: float | None = None
    max_abs_error: float | None = None
    mean_abs_error: float | None = None
    argmax_agreement: float | None = None
    acc_delta_pp: float | None = None
    n_eval_samples: int | None = None
    passed: bool | None = None

    extra: dict[str, Any] = Field(default_factory=dict)

    def write(self, out_dir: Path) -> Path:
        out_dir.mkdir(parents=True, exist_ok=True)
        path = out_dir / f"{self.run_id}.json"
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(self.model_dump_json(indent=2))
        tmp.replace(path)
        return path

    @classmethod
    def read(cls, path: Path) -> RunRecord:
        return cls.model_validate_json(path.read_text())


def make_run_id(
    *,
    benchmark: str,
    variant: dict[str, Any],
    compiler: str,
    params_mode: str,
    param_profile: str | None,
    backend: str,
    threads: int,
    track: str = "fixed-model",
) -> str:
    """Stable identifier of a configuration; the basis for resumability."""
    key = json.dumps(
        {
            "b": benchmark,
            "v": variant,
            "c": compiler,
            "m": params_mode,
            "p": param_profile,
            "be": backend,
            "t": threads,
            "tr": track,
        },
        sort_keys=True,
    )
    digest = hashlib.sha256(key.encode()).hexdigest()[:10]
    profile = param_profile or "auto"
    return f"{compiler}__{benchmark}__{profile}__{backend}__t{threads}__{digest}"
