"""Orion driver: PyTorch front end, Lattigo backend (in-process).

Each benchmark implementation lives in benchmarks/<category>/<id>/model.py and
exposes `build(weights) -> orion.nn.Module` and `to_input(sample) -> Tensor`.
"""

from __future__ import annotations

import resource
import time
from typing import Any

import numpy as np

from fhe_dnn_bench.driver_base import Artifact, Capabilities, DriverBase, ParamsMode, RawRun
from fhe_dnn_bench.metrics.keys import KeyInventory
from fhe_dnn_bench.metrics.memory import ciphertext_bytes
from fhe_dnn_bench.metrics.opcounts import CountingProxy, Op, OpCounts
from fhe_dnn_bench.metrics.timing import PhaseTimer
from fhe_dnn_bench.params import CKKSParams, ParamProfile
from fhe_dnn_bench.spec import BenchSpec
from fhe_dnn_bench.status import CompileError, ExecutionError, UnsupportedError
from fhe_dnn_bench.weights import generate_inputs, load_weights

# Orion's Python evaluator wraps every Lattigo call; mul_* rescale internally.
_EVALUATOR_OPS = {
    "rotate": Op.ROTATE,
    "add_scalar": Op.ADD,
    "sub_scalar": Op.ADD,
    "add_plaintext": Op.ADD,
    "sub_plaintext": Op.ADD,
    "add_ciphertext": Op.ADD,
    "sub_ciphertext": Op.ADD,
    "mul_plaintext": (Op.PTCT_MUL, Op.RESCALE),
    "mul_ciphertext": (Op.CTCT_MUL, Op.RELINEARIZE, Op.RESCALE),
    "rescale": Op.RESCALE,
    "mul_scalar": lambda _ct, scalar, _in_place: (
        Op.SCALAR_MUL if float(scalar).is_integer() else (Op.SCALAR_MUL, Op.RESCALE)
    ),
}
# Linear transforms and polynomial evaluation run inside Go; count calls only.
_LT_OPS = {"evaluate_transforms": "linear_transform"}
_POLY_OPS = {"evaluate_polynomial": "poly_eval"}
_BOOT_OPS = {"bootstrap": Op.BOOTSTRAP}


def _placed_bootstraps(net: Any) -> int:
    """Number of bootstraps Orion's placement attached to the network's layers."""
    from orion.nn.operations import Bootstrap

    return sum(isinstance(getattr(m, "bootstrapper", None), Bootstrap) for m in net.modules())


def _peak_rss_mib() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024  # KiB on Linux


def orion_config(params: CKKSParams, backend: str) -> dict[str, Any]:
    """Translate a shared profile into Orion's YAML configuration schema."""
    # Orion takes a fixed Hamming weight; map uniform ternary to its expected weight 2N/3.
    h = params.secret_hamming_weight or (2 * params.n) // 3
    config: dict[str, Any] = {
        "ckks_params": {
            "LogN": params.log_n,
            "LogQ": list(params.log_q),
            "LogP": list(params.log_p),
            "LogScale": params.log_scale,
            "H": h,
            "RingType": params.ring_type,
        },
        "orion": {
            "batch_size": 1,
            "margin": 2,
            "embedding_method": "hybrid",
            "backend": backend,
            "fuse_modules": True,
            "debug": False,
            "diags_path": "",
            "keys_path": "",
            "io_mode": "none",
        },
    }
    if params.bootstrapping is not None:
        config["boot_params"] = {"LogP": list(params.bootstrapping.log_p)}
    return config


class Driver(DriverBase):
    name = "orion"

    def capabilities(self) -> Capabilities:
        return Capabilities(
            backends=("lattigo", "openfhe", "heaan"),
            params_modes=(ParamsMode.FIXED,),
            schemes=("ckks",),
            gpu=False,  # the Cheddar GPU backend belongs to the separate GPU track
            dynamic_op_counts=True,
            static_op_counts=False,
        )

    # -- helpers -------------------------------------------------------------

    @staticmethod
    def _orion():
        try:
            import orion
            from orion.core.orion import scheme
        except ImportError as exc:
            raise UnsupportedError("Orion is not installed in this environment") from exc
        return orion, scheme

    @staticmethod
    def _instrument(scheme: Any, counts: OpCounts, rotations: set[int]) -> None:
        scheme.evaluator = CountingProxy(scheme.evaluator, _EVALUATOR_OPS, counts)
        scheme.lt_evaluator = CountingProxy(scheme.lt_evaluator, _LT_OPS, counts)
        scheme.poly_evaluator = CountingProxy(scheme.poly_evaluator, _POLY_OPS, counts)
        scheme.bootstrapper = CountingProxy(scheme.bootstrapper, _BOOT_OPS, counts)
        original_add_key = scheme.evaluator._target.add_rotation_key

        def add_rotation_key(amount: int) -> Any:
            rotations.add(int(amount))
            return original_add_key(amount)

        scheme.evaluator._target.add_rotation_key = add_rotation_key

    # -- interface -----------------------------------------------------------

    def compile(
        self,
        bench_spec: BenchSpec,
        params_mode: ParamsMode,
        params_profile: ParamProfile | None,
        backend: str,
    ) -> Artifact:
        if params_mode is ParamsMode.AUTO or params_profile is None:
            raise UnsupportedError(
                "Orion reads parameters from a config; it has no automatic selection"
            )
        orion, scheme = self._orion()
        import torch  # available wherever Orion is installed

        impl = self.load_implementation(bench_spec)
        # Record the secret Orion actually uses (it always takes a fixed Hamming weight).
        params = params_profile.params.model_copy(
            update={
                "secret_hamming_weight": orion_config(params_profile.params, backend)[
                    "ckks_params"
                ]["H"]
            }
        )
        workdir = self.artifact_dir(bench_spec, f"{params_profile.name}-{backend}")

        counts = OpCounts(source="dynamic:orion-python-evaluator")
        rotations: set[int] = set()
        start = time.perf_counter()
        try:
            orion.init_scheme(orion_config(params, backend))
            self._instrument(scheme, counts, rotations)
            net = impl.build(load_weights(bench_spec))
            # Range calibration uses the benchmark's own inputs (no training data needed).
            calib = torch.cat([impl.to_input(x) for x in generate_inputs(bench_spec)])
            orion.fit(net, calib)
            input_level = orion.compile(net)
        except UnsupportedError:
            raise
        except Exception as exc:
            raise CompileError(f"orion compile failed: {type(exc).__name__}: {exc}") from exc
        compile_s = time.perf_counter() - start

        bootstraps = _placed_bootstraps(net)
        if bootstraps and params.bootstrapping is None:
            # Orion would bootstrap anyway, with Lattigo's default bootstrapping moduli:
            # the run would no longer use the fixed profile (nor its security level).
            raise CompileError(
                f"the network needs {bootstraps} bootstrap(s) but profile "
                f"{params_profile.name} has no bootstrapping"
            )

        lt_keys = getattr(scheme.lt_evaluator._target, "saved_rotation_keys", set())
        rotations |= {int(k) for k in lt_keys}
        counts.total.clear()  # compile-time ops (e.g. fit) are not inference ops
        return Artifact(
            compiler=self.name,
            benchmark=bench_spec.id,
            backend=backend,
            params_mode=params_mode,
            profile=params_profile.name,
            workdir=workdir,
            params=params,
            compile_s=compile_s,
            compile_peak_ram_mib=_peak_rss_mib(),
            rot_keys=len(rotations - {0}),
            backend_version=f"orion@{orion.__version__}",
            metadata={
                "input_level": input_level,
                "bootstraps_placed": bootstraps,
                "bootstrapping_keys_counted": False,
            },
            handle={
                "net": net,
                "impl": impl,
                "counts": counts,
                "rotations": rotations,
                "scheme": scheme,
            },
        )

    def run(self, artifact: Artifact, inputs: np.ndarray, threads: int) -> RawRun:
        orion, _ = self._orion()
        h = artifact.handle
        net, impl, counts = h["net"], h["impl"], h["counts"]
        input_level = artifact.metadata["input_level"]
        timer = PhaseTimer()
        outputs = []
        counts.total.clear()
        try:
            for sample in inputs:
                x = impl.to_input(sample)
                with timer.phase("encrypt_s"):
                    ctxt = orion.encrypt(orion.encode(x, input_level))
                net.he()
                with timer.phase("eval_s"):
                    out_ctxt = net(ctxt)
                with timer.phase("decrypt_s"):
                    out = out_ctxt.decrypt().decode()
                outputs.append(np.asarray(out, dtype=np.float64).reshape(-1))
        except Exception as exc:
            raise ExecutionError(f"orion inference failed: {type(exc).__name__}: {exc}") from exc

        n = len(inputs)
        per_sample = {k: v / n for k, v in timer.phases.items()}
        dynamic = OpCounts(source=counts.source)
        for key, value in counts.total.items():
            dynamic.add(key, value // n)  # per-sample counts
        params = artifact.params
        assert params is not None
        return RawRun(
            outputs=np.stack(outputs),
            timings=per_sample,
            dynamic_ops=dynamic,
            keys=KeyInventory(relin=1, rotation=artifact.rot_keys or 0),
            peak_ram_mib=_peak_rss_mib(),
            ct_in_bytes=ciphertext_bytes(params.log_n, input_level + 1),
            ct_out_bytes=ciphertext_bytes(params.log_n, 1),
        )

    def microbenchmark(
        self, params: CKKSParams, backend: str, repeats: int
    ) -> dict[str, list[float]]:
        """Primitive op timings at the top level, used as reference-library costs.

        Calls the backend directly so that each primitive is timed alone
        (Orion's evaluator fuses rescale into multiplication). Relinearization
        is fused into MulRelin by the backend and is reported as zero.
        """
        orion, scheme = self._orion()
        import torch

        orion.init_scheme(orion_config(params, backend))
        be = scheme.backend
        level = params.levels
        x = orion.encrypt(orion.encode(torch.rand(params.slots), level))
        y = orion.encrypt(orion.encode(torch.rand(params.slots), level))
        pt = orion.encode(torch.rand(params.slots), level)
        a, b, p = x.ids[0], y.ids[0], pt.ids[0]
        scheme.evaluator.add_rotation_key(1)

        def fresh_product() -> Any:
            # Orion's RescaleNew rescales its input in place, so each repeat needs a new product.
            return be.MulRelinCiphertextNew(a, b)

        cases: dict[str, tuple[Any, Any]] = {
            Op.CTCT_MUL.value: (None, lambda _: be.MulRelinCiphertextNew(a, b)),
            Op.PTCT_MUL.value: (None, lambda _: be.MulPlaintextNew(a, p)),
            Op.ADD.value: (None, lambda _: be.AddCiphertextNew(a, b)),
            Op.SCALAR_MUL.value: (None, lambda _: be.MulScalarFloatNew(a, 0.5)),
            Op.ROTATE.value: (None, lambda _: be.RotateNew(a, 1)),
            Op.RESCALE.value: (fresh_product, lambda ct: be.RescaleNew(ct)),
        }
        if params.bootstrapping is not None:
            scheme.bootstrapper.generate_bootstrapper(params.slots)
            cases[Op.BOOTSTRAP.value] = (None, lambda _: be.Bootstrap(a, params.slots))

        results: dict[str, list[float]] = {
            Op.RELINEARIZE.value: [0.0] * repeats,
            Op.MOD_DROP.value: [0.0] * repeats,
        }
        for op, (prepare, fn) in cases.items():
            samples = []
            for _ in range(repeats):
                arg = prepare() if prepare else None
                start = time.perf_counter()
                out = fn(arg)
                samples.append(time.perf_counter() - start)
                be.DeleteCiphertext(out)
                if arg is not None and arg != out:
                    be.DeleteCiphertext(arg)
            results[op] = samples
        return results
