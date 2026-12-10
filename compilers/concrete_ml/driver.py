"""Concrete ML driver: torch front end, Concrete (TFHE) backend, in-process.

TFHE results form their own track and are never ranked against CKKS. Concrete
ML quantizes the float model; `n_bits` (variant key or FHE_BENCH_CML_NBITS,
default 5) sets weight/activation and rounding bit widths.

Each implementation (benchmarks/<category>/<id>/model.py) exposes
`build(weights) -> torch.nn.Module` and `to_input(sample) -> np.ndarray`.
"""

from __future__ import annotations

import os
import resource
import time

import numpy as np

from fhe_dnn_bench.driver_base import Artifact, Capabilities, DriverBase, ParamsMode, RawRun
from fhe_dnn_bench.metrics.opcounts import Op, OpCounts
from fhe_dnn_bench.metrics.timing import PhaseTimer
from fhe_dnn_bench.params import ParamProfile
from fhe_dnn_bench.spec import BenchSpec
from fhe_dnn_bench.status import CompileError, ExecutionError, UnsupportedError
from fhe_dnn_bench.weights import input_shape, load_weights, uniform

#: Best precision/time trade-off measured for tiny_mlp on an 8 GB host (see docs/VALIDATION.md).
DEFAULT_N_BITS = 5
CALIBRATION_SAMPLES = 256
CALIBRATION_SEED = 12345
SECURITY_NOTE = "Concrete optimizer targets 128-bit security (compiler-declared)"


def _peak_rss_mib() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


def static_counts(stats: dict) -> OpCounts:
    """Map Concrete circuit statistics onto the framework's op names."""
    counts = OpCounts(source="static:concrete-statistics")
    counts.add(Op.PBS, int(stats.get("programmable_bootstrap_count", 0)))
    counts.add(Op.KEY_SWITCH, int(stats.get("key_switch_count", 0)))
    counts.add(Op.ADD, int(stats.get("encrypted_addition_count", 0)))
    counts.add(Op.ADD, int(stats.get("clear_addition_count", 0)))
    counts.add(Op.SCALAR_MUL, int(stats.get("clear_multiplication_count", 0)))
    counts.add("packing_ks", int(stats.get("packing_key_switch_count", 0)))
    return counts


class Driver(DriverBase):
    name = "concrete_ml"

    def capabilities(self) -> Capabilities:
        return Capabilities(
            backends=("concrete",),
            params_modes=(
                ParamsMode.AUTO,
            ),  # the Concrete optimizer always chooses TFHE parameters
            schemes=("tfhe",),
            gpu=False,
            dynamic_op_counts=False,
            static_op_counts=True,
        )

    @staticmethod
    def _n_bits(spec: BenchSpec) -> int:
        return int(
            spec.base_variant.get("n_bits", os.environ.get("FHE_BENCH_CML_NBITS", DEFAULT_N_BITS))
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
                "Concrete ML selects TFHE parameters itself; CKKS profiles do not apply"
            )
        try:
            import torch
            from concrete.ml.torch.compile import compile_torch_model
        except ImportError as exc:
            raise UnsupportedError("Concrete ML is not installed in this environment") from exc

        impl = self.load_implementation(bench_spec)
        n_bits = self._n_bits(bench_spec)
        gen = bench_spec.inputs_generator
        low, high = (gen.low, gen.high) if gen else (-1.0, 1.0)
        calib = uniform(
            CALIBRATION_SEED, (CALIBRATION_SAMPLES, *input_shape(bench_spec)), low, high
        )

        model = impl.build(load_weights(bench_spec))
        start = time.perf_counter()
        try:
            qmodule = compile_torch_model(
                model,
                torch.tensor(calib, dtype=torch.float32),
                n_bits=n_bits,
                rounding_threshold_bits={"n_bits": n_bits, "method": "approximate"},
            )
        except Exception as exc:
            raise CompileError(f"concrete-ml compile failed: {type(exc).__name__}: {exc}") from exc
        compile_s = time.perf_counter() - start

        circuit = qmodule.fhe_circuit
        start = time.perf_counter()
        circuit.keygen()
        keygen_s = time.perf_counter() - start
        stats = dict(circuit.statistics)

        import concrete.ml

        return Artifact(
            compiler=self.name,
            benchmark=bench_spec.id,
            backend=backend,
            params_mode=params_mode,
            profile=None,
            workdir=self.artifact_dir(bench_spec, f"auto-{backend}-{n_bits}b"),
            params=None,
            compile_s=compile_s,
            compile_peak_ram_mib=_peak_rss_mib(),
            static_ops=static_counts(stats),
            backend_version=f"concrete-ml@{concrete.ml.__version__}",
            metadata={
                "n_bits": n_bits,
                "keygen_s": keygen_s,
                "reported_params": {
                    "scheme": "tfhe",
                    "n_bits": n_bits,
                    "p_error": stats.get("p_error"),
                    "global_p_error": stats.get("global_p_error"),
                    "complexity": stats.get("complexity"),
                    "security_note": SECURITY_NOTE,
                },
                "key_bytes": int(stats.get("size_of_bootstrap_keys", 0))
                + int(stats.get("size_of_keyswitch_keys", 0)),
                "ct_in_bytes": int(stats.get("size_of_inputs", 0)) or None,
                "ct_out_bytes": int(stats.get("size_of_outputs", 0)) or None,
            },
            handle={"qmodule": qmodule, "impl": impl},
        )

    def run(self, artifact: Artifact, inputs: np.ndarray, threads: int) -> RawRun:
        qmodule, impl = artifact.handle["qmodule"], artifact.handle["impl"]
        circuit = qmodule.fhe_circuit
        timer = PhaseTimer()
        outputs = []
        try:
            for sample in inputs:
                with timer.phase("encrypt_s"):
                    encrypted = circuit.encrypt(qmodule.quantize_input(impl.to_input(sample)))
                with timer.phase("eval_s"):
                    result = circuit.run(encrypted)
                with timer.phase("decrypt_s"):
                    out = qmodule.dequantize_output(circuit.decrypt(result))
                outputs.append(np.asarray(out, dtype=np.float64).reshape(-1))
        except Exception as exc:
            raise ExecutionError(
                f"concrete-ml inference failed: {type(exc).__name__}: {exc}"
            ) from exc
        n = len(inputs)
        meta = artifact.metadata
        return RawRun(
            outputs=np.stack(outputs),
            timings={"keygen_s": meta["keygen_s"], **{k: v / n for k, v in timer.phases.items()}},
            key_bytes=meta["key_bytes"] or None,
            peak_ram_mib=_peak_rss_mib(),
            ct_in_bytes=meta["ct_in_bytes"],
            ct_out_bytes=meta["ct_out_bytes"],
        )
