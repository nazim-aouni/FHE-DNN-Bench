"""Orion driver: PyTorch front end, Lattigo backend (in-process).

Each benchmark implementation lives in benchmarks/<category>/<id>/model.py and
exposes `build(weights) -> orion.nn.Module` and `to_input(sample) -> Tensor`.
Table 2 specs (`torch_model`) build Orion's own model classes
(fhe_dnn_bench.models.orion_native) and fit them as Orion's examples do.
"""

from __future__ import annotations

import os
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


def _main_path_depth(net: Any) -> int:
    """Multiplicative depth along the main path: leaf modules' depths, without shortcuts.

    Matches the paper's "Depth" for sequential networks; residual shortcuts run in
    parallel with the main path and are left out. Bootstraps are not counted.
    """
    from orion.nn.operations import Bootstrap

    total = 0
    for name, module in net.named_modules():
        if list(module.children()) or isinstance(module, Bootstrap) or "shortcut" in name:
            continue
        depth = getattr(module, "depth", None)
        if isinstance(depth, int):
            total += depth
    return total


class _LTBackendProxy:
    """Counts the rotations of Orion's linear transforms, which run inside Go.

    Each evaluation of a transform performs one rotation per Galois key it needs
    (double-hoisted baby-step giant-step), so the count is the size of that key set.
    """

    def __init__(self, inner: Any, lt_evaluator: Any, stats: dict[str, float]) -> None:
        self._inner = inner
        self._lt = lt_evaluator
        self._stats = stats
        self._keys: dict[int, int] = {}

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)

    def EvaluateLinearTransform(self, transform_id: int, ct: Any) -> Any:  # noqa: N802
        if transform_id not in self._keys:
            keys = self._inner.GetLinearTransformRotationKeys(transform_id)
            self._keys[transform_id] = len([k for k in keys if int(k) != 0])
        self._stats["rot_lt"] += self._keys[transform_id]
        return self._inner.EvaluateLinearTransform(transform_id, ct)


def _time_io(lt_evaluator: Any, stats: dict[str, float]) -> None:
    """Time Orion's disk loads of keys and diagonals (io_mode save), to report them apart."""
    for name in (
        "load_rotation_keys",
        "load_plaintext_diagonals",
        "remove_rotation_keys",
        "remove_plaintext_diagonals",
    ):
        original = getattr(lt_evaluator, name)

        def timed(*args: Any, _fn: Any = original, **kwargs: Any) -> Any:
            start = time.perf_counter()
            try:
                return _fn(*args, **kwargs)
            finally:
                stats["io_s"] += time.perf_counter() - start

        setattr(lt_evaluator, name, timed)


def _peak_rss_mib() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024  # KiB on Linux


def _h5py_track_order_shim() -> None:
    """Let h5py's Group.require_group accept track_order, as Orion's disk mode calls it.

    Orion (lt_evaluator.py) calls ``require_group("diagonals", track_order=True)``, a
    keyword that h5py's require_group does not take (no released version does), so
    io_mode "save" fails at compile time. This wrapper, applied in the harness process
    only, creates the group with the keyword when it does not exist yet. Orion's source
    is unchanged.
    """
    import inspect

    import h5py

    original = h5py.Group.require_group
    if "kwds" in inspect.signature(original).parameters or getattr(original, "_fdb", False):
        return

    def require_group(self, name, **kwds):
        if name in self:
            return original(self, name)
        return self.create_group(name, **kwds)

    require_group._fdb = True  # type: ignore[attr-defined]
    h5py.Group.require_group = require_group


def orion_config(
    params: CKKSParams, backend: str, io_mode: str = "none", workdir: Any = None
) -> dict[str, Any]:
    """Translate a shared profile into Orion's YAML configuration schema.

    io_mode "save" keeps rotation keys and plaintext diagonals in HDF5 files under
    `workdir` and loads them during inference (Orion's mechanism for large networks).
    """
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
            "diags_path": str(workdir / "diagonals.h5") if io_mode != "none" else "",
            "keys_path": str(workdir / "keys.h5") if io_mode != "none" else "",
            "io_mode": io_mode,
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
        native = bench_spec.torch_model is not None
        # ORION_IO_MODE=save moves keys and diagonals to disk for any row (e.g. a rerun
        # after an OOM); the mode used is recorded in the artifact metadata.
        io_mode = os.environ.get("ORION_IO_MODE") or bench_spec.compiler_options.get(
            "orion", {}
        ).get("io_mode", "none")
        if io_mode != "none":
            _h5py_track_order_shim()
            for stale in workdir.glob("*.h5"):  # Orion reuses existing entries otherwise
                stale.unlink()

        counts = OpCounts(source="dynamic:orion-python-evaluator")
        rotations: set[int] = set()
        start = time.perf_counter()
        try:
            orion.init_scheme(orion_config(params, backend, io_mode, workdir))
            self._instrument(scheme, counts, rotations)
            if native:
                from fhe_dnn_bench.models import orion_native

                net = impl.build(None)
                # As in Orion's examples: fit on the evaluated input, or the training set.
                orion.fit(net, orion_native.fit_data(bench_spec, generate_inputs(bench_spec)))
            else:
                net = impl.build(load_weights(bench_spec))
                # Range calibration uses the benchmark's own inputs (no training data).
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

        lt_target = scheme.lt_evaluator._target
        lt_keys = getattr(lt_target, "saved_rotation_keys", set())
        rotations |= {int(k) for k in lt_keys}
        counts.total.clear()  # compile-time ops (e.g. fit) are not inference ops
        stats = {"rot_lt": 0.0, "io_s": 0.0}
        lt_target.backend = _LTBackendProxy(lt_target.backend, lt_target, stats)
        if io_mode != "none":
            _time_io(lt_target, stats)
        metadata: dict[str, Any] = {
            "input_level": input_level,
            "bootstraps_placed": bootstraps,
            "depth_main_path": _main_path_depth(net),
            "io_mode": io_mode,
            "bootstrapping_keys_counted": False,
        }
        if native:
            from fhe_dnn_bench.models import orion_native

            cached = orion_native.load_cached(bench_spec)
            metadata.update(
                model=bench_spec.torch_model,
                params_m=cached["params_m"],
                flops_m=cached["flops_m"],
                weights=orion_native.weights_info(bench_spec),
            )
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
            metadata=metadata,
            handle={
                "net": net,
                "impl": impl,
                "counts": counts,
                "rotations": rotations,
                "scheme": scheme,
                "stats": stats,
            },
        )

    def run(self, artifact: Artifact, inputs: np.ndarray, threads: int) -> RawRun:
        orion, _ = self._orion()
        h = artifact.handle
        net, impl, counts = h["net"], h["impl"], h["counts"]
        input_level = artifact.metadata["input_level"]
        stats = h["stats"]
        timer = PhaseTimer()
        outputs = []
        counts.total.clear()
        stats["rot_lt"] = stats["io_s"] = 0.0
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
        if artifact.metadata.get("io_mode", "none") != "none":
            per_sample["io_s"] = stats["io_s"] / n  # disk loads inside eval_s
        dynamic = OpCounts(source=counts.source)
        for key, value in counts.total.items():
            dynamic.add(key, value // n)  # per-sample counts
        dynamic.add("rot_lt", int(stats["rot_lt"]) // n)  # rotations inside linear transforms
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
