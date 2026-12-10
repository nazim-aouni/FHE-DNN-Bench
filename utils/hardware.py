"""Host description and thread control, recorded with every run."""

from __future__ import annotations

import os
import platform
import socket
from pathlib import Path

from fhe_dnn_bench.metrics.schema import Hardware

THREAD_ENV_VARS = ("OMP_NUM_THREADS", "GOMAXPROCS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")


def _read(path: str) -> str | None:
    try:
        return Path(path).read_text().strip()
    except OSError:
        return None


def _cpu_model() -> str:
    info = _read("/proc/cpuinfo") or ""
    for line in info.splitlines():
        if line.startswith("model name"):
            return line.split(":", 1)[1].strip()
    return platform.processor() or platform.machine()


def _physical_cores() -> int | None:
    info = _read("/proc/cpuinfo")
    if not info:
        return None
    pairs = set()
    phys = core = None
    for line in info.splitlines():
        if line.startswith("physical id"):
            phys = line.split(":", 1)[1].strip()
        elif line.startswith("core id"):
            core = line.split(":", 1)[1].strip()
        elif not line.strip() and phys is not None and core is not None:
            pairs.add((phys, core))
            phys = core = None
    if phys is not None and core is not None:
        pairs.add((phys, core))
    return len(pairs) or None


def _turbo() -> str | None:
    intel = _read("/sys/devices/system/cpu/intel_pstate/no_turbo")
    if intel is not None:
        return "off" if intel == "1" else "on"
    boost = _read("/sys/devices/system/cpu/cpufreq/boost")
    if boost is not None:
        return "on" if boost == "1" else "off"
    return None


def _mem_total_mib() -> float | None:
    info = _read("/proc/meminfo") or ""
    for line in info.splitlines():
        if line.startswith("MemTotal:"):
            return int(line.split()[1]) / 1024
    return None


def describe(threads: int, cpu_list: str | None = None) -> Hardware:
    return Hardware(
        cpu=_cpu_model(),
        cores_physical=_physical_cores(),
        cores_logical=os.cpu_count(),
        threads=threads,
        cpu_list=cpu_list,
        governor=_read("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor"),
        turbo=_turbo(),
        smt=_read("/sys/devices/system/cpu/smt/control"),
        mem_total_mib=_mem_total_mib(),
        kernel=platform.release(),
        host=socket.gethostname(),
    )


def allowed_cpus() -> list[int]:
    """CPUs this process may run on (a batch scheduler such as SLURM restricts them)."""
    try:
        return sorted(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        return list(range(os.cpu_count() or 1))


def resolve_threads(spec: str | int) -> int:
    """'N' (or 'all') means every usable physical core; otherwise a positive integer.

    Inside a CPU allocation smaller than the machine (e.g. `sbatch -c 16`), N is the
    size of that allocation, assuming one hardware thread per core as on most HPC nodes.
    """
    if isinstance(spec, int):
        return spec
    if spec.upper() in ("N", "ALL"):
        allowed = len(allowed_cpus())
        if allowed < (os.cpu_count() or allowed):
            return allowed
        return _physical_cores() or allowed
    value = int(spec)
    if value < 1:
        raise ValueError("threads must be >= 1")
    return value


def cpu_list_for(threads: int, first_cpu: int = 0) -> str:
    """CPU list for taskset / --cpuset-cpus: `threads` CPUs from the allowed set.

    `first_cpu` is an offset into the allowed CPUs, not an absolute CPU id, so pinning
    stays inside a scheduler allocation that does not start at CPU 0.
    """
    cpus = allowed_cpus()[first_cpu : first_cpu + threads]
    if len(cpus) < threads:
        raise ValueError(
            f"{threads} threads requested but only {len(allowed_cpus())} CPUs are available"
        )
    ranges: list[str] = []
    start = prev = cpus[0]
    for cpu in [*cpus[1:], None]:
        if cpu is not None and cpu == prev + 1:
            prev = cpu
            continue
        ranges.append(str(start) if start == prev else f"{start}-{prev}")
        if cpu is not None:
            start = prev = cpu
    return ",".join(ranges)


def thread_env(threads: int) -> dict[str, str]:
    return {var: str(threads) for var in THREAD_ENV_VARS}


def apply_thread_env(threads: int) -> None:
    os.environ.update(thread_env(threads))
