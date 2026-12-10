"""Microsoft EVA driver: Python vector-program front end, SEAL 3.6 backend, in-process.

EVA selects the ring degree and modulus chain from input scales and output
ranges, so only `auto` mode is supported. SEAL's last prime is the special
(key-switching) prime, which gives the full chain for the security check.

Each implementation (benchmarks/<category>/<id>/model.py) exposes
`build(weights) -> EvaProgram`, `inputs(sample) -> dict` and `output(dict) -> ndarray`.
"""

from __future__ import annotations

import resource
import time

import numpy as np

from fhe_dnn_bench.driver_base import Artifact, Capabilities, DriverBase, ParamsMode, RawRun
from fhe_dnn_bench.metrics.keys import KeyInventory
from fhe_dnn_bench.metrics.opcounts import count_eva_dot
from fhe_dnn_bench.metrics.timing import PhaseTimer
from fhe_dnn_bench.params import CKKSParams, ParamProfile
from fhe_dnn_bench.spec import BenchSpec
from fhe_dnn_bench.status import CompileError, ExecutionError, UnsupportedError
from fhe_dnn_bench.weights import load_weights


def _peak_rss_mib() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


def ckks_params(prime_bits: list[int], poly_modulus_degree: int, log_scale: int) -> CKKSParams:
    """SEAL convention: the last prime of the coefficient modulus is the special prime P."""
    return CKKSParams(
        log_n=poly_modulus_degree.bit_length() - 1,
        log_q=list(prime_bits[:-1]),
        log_p=[prime_bits[-1]],
        log_scale=min(log_scale, max(prime_bits[:-1])),
    )


class Driver(DriverBase):
    name = "eva"

    def capabilities(self) -> Capabilities:
        return Capabilities(
            backends=("seal",),
            params_modes=(ParamsMode.AUTO,),
            schemes=("ckks",),
            gpu=False,
            dynamic_op_counts=False,
            static_op_counts=True,
        )

    def compile(
        self,
        bench_spec: BenchSpec,
        params_mode: ParamsMode,
        params_profile: ParamProfile | None,
        backend: str,
    ) -> Artifact:
        if params_mode is not ParamsMode.AUTO:
            raise UnsupportedError(
                "EVA derives N and the modulus chain itself; fixed profiles do not apply"
            )
        try:
            import eva
            from eva.ckks import CKKSCompiler
            from eva.seal import generate_keys
        except ImportError as exc:
            raise UnsupportedError("EVA is not installed in this environment") from exc

        impl = self.load_implementation(bench_spec)
        program = impl.build(load_weights(bench_spec))
        start = time.perf_counter()
        try:
            compiled, params, signature = CKKSCompiler(config={"warn_vec_size": "false"}).compile(
                program
            )
        except Exception as exc:
            raise CompileError(f"EVA compile failed: {type(exc).__name__}: {exc}") from exc
        compile_s = time.perf_counter() - start

        start = time.perf_counter()
        public_ctx, secret_ctx = generate_keys(params)
        keygen_s = time.perf_counter() - start

        rotations = sorted(int(r) for r in params.rotations)
        return Artifact(
            compiler=self.name,
            benchmark=bench_spec.id,
            backend=backend,
            params_mode=params_mode,
            profile=None,
            workdir=self.artifact_dir(bench_spec, f"auto-{backend}"),
            params=ckks_params(
                list(params.prime_bits), int(params.poly_modulus_degree), impl.INPUT_SCALE
            ),
            compile_s=compile_s,
            compile_peak_ram_mib=_peak_rss_mib(),
            static_ops=count_eva_dot(compiled.to_DOT()),
            rot_keys=len(set(rotations) - {0}),
            backend_version=f"eva@{getattr(eva, '__version__', '1.0.1')}/seal-3.6.4",
            metadata={
                "keygen_s": keygen_s,
                "rotations": rotations,
                "prime_bits": list(params.prime_bits),
            },
            handle={
                "compiled": compiled,
                "signature": signature,
                "public": public_ctx,
                "secret": secret_ctx,
                "impl": impl,
            },
        )

    def run(self, artifact: Artifact, inputs: np.ndarray, threads: int) -> RawRun:
        h = artifact.handle
        timer = PhaseTimer()
        outputs = []
        try:
            for sample in inputs:
                with timer.phase("encrypt_s"):
                    enc = h["public"].encrypt(h["impl"].inputs(sample), h["signature"])
                with timer.phase("eval_s"):
                    res = h["public"].execute(h["compiled"], enc)
                with timer.phase("decrypt_s"):
                    out = h["secret"].decrypt(res, h["signature"])
                outputs.append(h["impl"].output(out))
        except Exception as exc:
            raise ExecutionError(f"EVA execution failed: {type(exc).__name__}: {exc}") from exc
        n = len(inputs)
        return RawRun(
            outputs=np.stack(outputs),
            timings={
                "keygen_s": artifact.metadata["keygen_s"],
                **{k: v / n for k, v in timer.phases.items()},
            },
            keys=KeyInventory(relin=1, rotation=artifact.rot_keys or 0),
            peak_ram_mib=_peak_rss_mib(),
        )
