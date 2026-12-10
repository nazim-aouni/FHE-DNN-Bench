"""Hecate / DaCapo driver (corelab-src/dacapo): Python tracing frontend, MLIR optimizer,
SEAL-based HEVM runtime.

Pipeline: the implementation registers a traced function with the `hecate` frontend
(earth dialect), `hecate-opt` applies a scale-management pass and lowers to the
CKKS dialect plus an `.hevm` bytecode file, and the SEAL HEVM executes it in-process.

Scale management pass (FHE_BENCH_HECATE_PASS or the spec's base variant `pass`):
  elasm  (default) error-latency-aware scale management, Hecate (CGO'22)
  pars   scale management for bootstrapped models
  eva    waterline rescaling, as in EVA (PLDI'20)
  dacapo automatic bootstrapping placement, DaCapo (USENIX Security'24)

The public SEAL HEVM has no bootstrapping: its `bootstrap` op decrypts and re-encrypts
with the secret key. Programs containing bootstrapping are therefore refused on this
backend; real DaCapo bootstrapping requires the proprietary HEaaN runtime. The SEAL
latency profile also has no bootstrap entry, so `--dacapo` inserts bootstrapping even
where it is not needed.

Parameters are fixed by the runtime (N = 2^15, fourteen 60-bit primes, the last being
the special prime), so only `auto` mode is supported. The waterline (minimum scale,
default 40 bits) comes from FHE_BENCH_HECATE_WATERLINE or the base variant `waterline`.
"""

from __future__ import annotations

import os
import re
import resource
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np

from fhe_dnn_bench.driver_base import Artifact, Capabilities, DriverBase, ParamsMode, RawRun
from fhe_dnn_bench.metrics.keys import KeyInventory
from fhe_dnn_bench.metrics.opcounts import Op, count_hecate_mlir
from fhe_dnn_bench.metrics.timing import PhaseTimer
from fhe_dnn_bench.params import CKKSParams, ParamProfile
from fhe_dnn_bench.spec import BenchSpec
from fhe_dnn_bench.status import CompileError, ExecutionError, UnsupportedError
from fhe_dnn_bench.weights import load_weights

HECATE = Path(os.environ.get("HECATE", "/opt/dacapo"))
HECATE_OPT = Path(os.environ.get("HECATE_OPT", HECATE / "build" / "bin" / "hecate-opt"))
PASSES = ("elasm", "pars", "eva", "dacapo")
DEFAULT_PASS = "elasm"
DEFAULT_WATERLINE = 40

# SEAL_HEVM.cpp: N = 2^15 and L = 14 primes of 60 bits; SEAL uses the last as P.
RUNTIME_PARAMS = CKKSParams(log_n=15, log_q=[60] * 13, log_p=[60], log_scale=DEFAULT_WATERLINE)
ROTATE_OFFSET = re.compile(r'"ckks\.rotatec"\([^)]*\) <\{offset = array<i64: (-?\d+)>')
# The runtime generates SEAL's default Galois keys, not per-program ones: steps +-2^k
# for k < log2(slots), plus conjugation. `rot_keys` counts the offsets the program uses.
SEAL_DEFAULT_ROTATION_KEYS = 2 * (RUNTIME_PARAMS.log_n - 1)


def _peak_rss_mib() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


class Driver(DriverBase):
    name = "hecate"

    def capabilities(self) -> Capabilities:
        return Capabilities(
            backends=("seal",),
            params_modes=(ParamsMode.AUTO,),
            schemes=("ckks",),
            gpu=False,
            dynamic_op_counts=False,
            static_op_counts=True,
        )

    @staticmethod
    def _options(spec: BenchSpec) -> tuple[str, int]:
        variant = spec.base_variant
        env = os.environ
        scale_pass = str(variant.get("pass", env.get("FHE_BENCH_HECATE_PASS", DEFAULT_PASS)))
        waterline = int(
            variant.get("waterline", env.get("FHE_BENCH_HECATE_WATERLINE", DEFAULT_WATERLINE))
        )
        if scale_pass not in PASSES:
            raise UnsupportedError(f"hecate: unknown pass '{scale_pass}', expected one of {PASSES}")
        return scale_pass, waterline

    def compile(
        self,
        bench_spec: BenchSpec,
        params_mode: ParamsMode,
        params_profile: ParamProfile | None,
        backend: str,
    ) -> Artifact:
        if params_mode is not ParamsMode.AUTO:
            raise UnsupportedError(
                "The SEAL HEVM fixes N and the modulus chain; CKKS profiles do not apply"
            )
        try:
            import hecate as hc
        except (ImportError, KeyError, OSError) as exc:
            raise UnsupportedError(f"hecate frontend unavailable: {exc}") from exc
        if not HECATE_OPT.is_file():
            raise UnsupportedError(f"hecate-opt not found at {HECATE_OPT}")

        scale_pass, waterline = self._options(bench_spec)
        workdir = self.artifact_dir(bench_spec, f"auto-{backend}-{scale_pass}-w{waterline}")
        impl = self.load_implementation(bench_spec)

        start = time.perf_counter()
        try:
            impl.build(load_weights(bench_spec))
            traced = Path(hc.save(str(workdir), str(workdir)))
        except Exception as exc:
            raise CompileError(f"Hecate tracing failed: {type(exc).__name__}: {exc}") from exc
        trace_s = time.perf_counter() - start

        optimized = workdir / f"{bench_spec.id}.{scale_pass}.{waterline}.mlir"
        cmd = [
            str(HECATE_OPT),
            f"--{scale_pass}",
            f"--ckks-config={HECATE / 'profiled_SEAL_CPU.json'}",
            f"--waterline={waterline}",
            str(traced),
            "-o",
            str(optimized),
        ]
        start = time.perf_counter()
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=self.timeout_s)
        opt_s = time.perf_counter() - start
        if proc.returncode != 0:
            raise CompileError(f"hecate-opt failed ({proc.returncode}): {proc.stderr[-2000:]}")

        optimized_ir = optimized.read_text()
        static_ops = count_hecate_mlir(optimized_ir)
        offsets = sorted({int(k) for k in ROTATE_OFFSET.findall(optimized_ir)} - {0})
        if static_ops.total.get(Op.BOOTSTRAP.value, 0):
            raise UnsupportedError(
                f"hecate-opt --{scale_pass} placed bootstrapping, which the SEAL HEVM only "
                "emulates by decrypting; run it on a HEaaN runtime or choose a leveled pass"
            )

        func = f"_hecate_{impl.FUNC_NAME}"
        vm, keygen_s, key_bytes = self._load_vm(
            workdir, workdir / f"{func}.cst", workdir / f"{optimized.stem}.{func}.hevm"
        )
        return Artifact(
            compiler=self.name,
            benchmark=bench_spec.id,
            backend=backend,
            params_mode=params_mode,
            profile=None,
            workdir=workdir,
            params=RUNTIME_PARAMS.model_copy(update={"log_scale": waterline}),
            compile_s=trace_s + opt_s,
            compile_peak_ram_mib=_peak_rss_mib(),
            static_ops=static_ops,
            rot_keys=len(offsets),
            backend_version="hecate@4616402/seal-4.0.0",
            metadata={
                "pass": scale_pass,
                "waterline": waterline,
                "rotation_offsets": offsets,
                "generated_rotation_keys": SEAL_DEFAULT_ROTATION_KEYS,
                "trace_s": trace_s,
                "optimize_s": opt_s,
                "keygen_s": keygen_s,
                "key_bytes": key_bytes,
                "optimizer_log": (proc.stdout + proc.stderr).strip()[-500:],
            },
            handle={"impl": impl, "vm": vm},
        )

    @staticmethod
    def _load_vm(workdir: Path, cst: Path, hevm: Path):
        """Generate keys, load them and the program into a SEAL HEVM, then drop the key files.

        Keys are generated once per artifact and reused across timed runs, as for the
        other in-process drivers. The serialized keys (~2.6 GB) are deleted once loaded.
        """
        import hecate as hc
        from hecate import runner

        key_dir = Path(tempfile.mkdtemp(prefix="seal-keys-", dir=workdir))
        try:
            start = time.perf_counter()
            runner.lw.create_context(str(key_dir).encode())
            keygen_s = time.perf_counter() - start
            key_bytes = sum((key_dir / f).stat().st_size for f in ("gal.seal", "relin.seal"))
            vm = hc.HEVM(str(key_dir))
            vm.load(str(cst), str(hevm))
        except Exception as exc:
            raise CompileError(f"HEVM setup failed: {type(exc).__name__}: {exc}") from exc
        finally:
            shutil.rmtree(key_dir, ignore_errors=True)
        return vm, keygen_s, key_bytes

    def run(self, artifact: Artifact, inputs: np.ndarray, threads: int) -> RawRun:
        from hecate import runner

        h = artifact.handle
        vm = h["vm"]
        timer = PhaseTimer()
        outputs = []
        try:
            for sample in inputs:
                with timer.phase("encrypt_s"):
                    for i, vec in enumerate(h["impl"].inputs(sample)):
                        vm.setInput(i, np.ascontiguousarray(vec, dtype=np.float64))
                with timer.phase("eval_s"):
                    runner.lw.run(vm.vm)
                with timer.phase("decrypt_s"):
                    slots = vm.getOutput()
                outputs.append(h["impl"].output(slots))
        except Exception as exc:
            raise ExecutionError(f"HEVM execution failed: {type(exc).__name__}: {exc}") from exc
        n = len(inputs)
        return RawRun(
            outputs=np.stack(outputs),
            timings={
                "keygen_s": artifact.metadata["keygen_s"],
                **{k: v / n for k, v in timer.phases.items()},
            },
            # Rotation keys the program needs; the runtime actually generates
            # SEAL_DEFAULT_ROTATION_KEYS, whose size is what key_bytes measures.
            keys=KeyInventory(relin=1, rotation=artifact.rot_keys or 0),
            key_bytes=artifact.metadata["key_bytes"],
            peak_ram_mib=_peak_rss_mib(),
        )
