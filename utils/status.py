"""Run outcome taxonomy. A failure is a result, not a gap in the data."""

from __future__ import annotations

from enum import Enum


class RunStatus(str, Enum):
    OK = "ok"
    COMPILE_FAIL = "compile_fail"
    RUN_FAIL = "run_fail"
    TIMEOUT = "timeout"
    OOM = "oom"
    WRONG_OUTPUT = "wrong_output"
    UNSUPPORTED = "unsupported"


class BenchError(Exception):
    """Base class for errors that map onto a RunStatus."""

    status: RunStatus = RunStatus.RUN_FAIL

    def __init__(self, message: str, *, log: str | None = None) -> None:
        super().__init__(message)
        self.log = log


class UnsupportedError(BenchError):
    status = RunStatus.UNSUPPORTED


class CompileError(BenchError):
    status = RunStatus.COMPILE_FAIL


class ExecutionError(BenchError):
    status = RunStatus.RUN_FAIL


class BenchTimeoutError(BenchError):
    status = RunStatus.TIMEOUT


class OutOfMemoryError(BenchError):
    status = RunStatus.OOM
