"""Subprocess execution with timeouts, peak-memory capture and status mapping."""

from __future__ import annotations

import os
import shutil
import signal
import subprocess
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from fhe_dnn_bench.metrics.memory import parse_time_v
from fhe_dnn_bench.status import BenchTimeoutError, OutOfMemoryError

GNU_TIME = "/usr/bin/time"
_OOM_EXIT_CODES = {137, -signal.SIGKILL}


@dataclass(frozen=True)
class ProcResult:
    args: tuple[str, ...]
    returncode: int
    stdout: str
    stderr: str
    elapsed_s: float
    peak_rss_mib: float | None

    def check(self, error_cls: type[Exception], what: str) -> ProcResult:
        if self.returncode != 0:
            tail = "\n".join(self.stderr.strip().splitlines()[-30:])
            raise error_cls(f"{what} failed (exit {self.returncode})", log=tail)  # type: ignore[call-arg]
        return self


def run(
    cmd: Sequence[str | os.PathLike[str]],
    *,
    cwd: Path | None = None,
    env: Mapping[str, str] | None = None,
    timeout_s: float | None = None,
    measure_memory: bool = True,
) -> ProcResult:
    """Run `cmd`; raise BenchTimeoutError or OutOfMemoryError, return the result otherwise."""
    args = [str(c) for c in cmd]
    use_time = measure_memory and Path(GNU_TIME).exists()
    if use_time:
        args = [GNU_TIME, "-v", *args]
    full_env = {**os.environ, **(env or {})}
    start = time.perf_counter()
    try:
        proc = subprocess.run(
            args,
            cwd=cwd,
            env=full_env,
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise BenchTimeoutError(f"'{' '.join(args)}' exceeded {timeout_s}s") from exc
    elapsed = time.perf_counter() - start
    if proc.returncode in _OOM_EXIT_CODES:
        raise OutOfMemoryError(f"'{args[-1]}' was killed (likely OOM)", log=proc.stderr[-4000:])
    return ProcResult(
        args=tuple(args),
        returncode=proc.returncode,
        stdout=proc.stdout,
        stderr=proc.stderr,
        elapsed_s=elapsed,
        peak_rss_mib=parse_time_v(proc.stderr) if use_time else None,
    )


def require_tool(name: str) -> str:
    path = shutil.which(name)
    if path is None:
        raise FileNotFoundError(f"required tool '{name}' not found on PATH")
    return path
