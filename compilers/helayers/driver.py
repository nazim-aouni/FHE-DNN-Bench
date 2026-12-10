"""IBM HElayers driver: ONNX front end, SEAL / OpenFHE / Lattigo CKKS backends, in-process.

HElayers is distributed as binaries (pyhelayers); the source is not public.
Its optimizer chooses packing (tile layout) and CKKS parameters; a fixed
profile is passed as an HeConfigRequirement (slots, depth, precision), so the
primes are still chosen by HElayers. Model weights are kept in plaintext
(HElayers encrypts them by default), matching the other compilers.

Operation counts come from replaying the compiled profile on a MockupContext.
"""

from __future__ import annotations

import json
import re
import resource
import time

import numpy as np

from fhe_dnn_bench.driver_base import Artifact, Capabilities, DriverBase, ParamsMode, RawRun
from fhe_dnn_bench.metrics.opcounts import Op, OpCounts
from fhe_dnn_bench.metrics.timing import PhaseTimer
from fhe_dnn_bench.params import CKKSParams, ParamProfile
from fhe_dnn_bench.spec import BenchSpec
from fhe_dnn_bench.status import CompileError, ExecutionError, UnsupportedError
from fhe_dnn_bench.weights import load_weights

CONTEXTS = {"seal": "SealCkksContext", "openfhe": "OpenFheCkksContext", "lattigo": "LattigoContext"}

# MockupContext statistic names -> framework ops.
_MOCKUP_OPS = {
    "rotate": Op.ROTATE,
    "multiply": Op.CTCT_MUL,
    "square": Op.CTCT_MUL,
    "multiplyPlain": Op.PTCT_MUL,
    "multiplyScalar": Op.SCALAR_MUL,
    "add": Op.ADD,
    "addPlain": Op.ADD,
    "addScalar": Op.ADD,
    "sub": Op.ADD,
    "subPlain": Op.ADD,
    "relinearize": Op.RELINEARIZE,
    "rescale": Op.RESCALE,
    "bootstrap": Op.BOOTSTRAP,
}
_STAT_LINE = re.compile(r"^\s*(\w+)\s*:\s*(\d+)\s*$", re.M)


def _peak_rss_mib() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


def parse_mockup_stats(text: str) -> OpCounts:
    counts = OpCounts(source="static:helayers-mockup-replay")
    for name, value in _STAT_LINE.findall(text):
        counts.add(_MOCKUP_OPS.get(name, name), int(value))
    return counts


def config_requirement(h, params: CKKSParams):
    """Profile -> HeConfigRequirement: slots, depth, fractional and integer precision."""
    return h.HeConfigRequirement(
        num_slots=params.slots,
        multiplication_depth=params.levels,
        fractional_part_precision=params.log_scale,
        integer_part_precision=params.log_q[0] - params.log_scale,
        security_level=128,
    )


def _profile_json(profile) -> dict:
    return json.loads(profile.to_string())


class Driver(DriverBase):
    name = "helayers"

    def capabilities(self) -> Capabilities:
        return Capabilities(
            backends=tuple(CONTEXTS),
            params_modes=(ParamsMode.AUTO, ParamsMode.FIXED),
            schemes=("ckks",),
            gpu=False,
            dynamic_op_counts=False,
            static_op_counts=True,
        )

    @staticmethod
    def _helayers():
        try:
            import pyhelayers
        except ImportError as exc:
            raise UnsupportedError("pyhelayers is not installed in this environment") from exc
        return pyhelayers

    def compile(
        self,
        bench_spec: BenchSpec,
        params_mode: ParamsMode,
        params_profile: ParamProfile | None,
        backend: str,
    ) -> Artifact:
        h = self._helayers()
        impl = self.load_implementation(bench_spec)
        tag = f"{params_profile.name if params_profile else 'auto'}-{backend}"
        workdir = self.artifact_dir(bench_spec, tag)
        onnx_path = impl.export(load_weights(bench_spec), workdir / "model.onnx")

        start = time.perf_counter()
        try:
            plain = h.NeuralNetPlain()
            plain.init_from_files(h.PlainModelHyperParams(), [str(onnx_path)])
            req = h.HeRunRequirements()
            req.set_he_context_options([getattr(h, CONTEXTS[backend])()])
            req.optimize_for_batch_size(1)
            req.set_model_encrypted(False)
            if params_mode is ParamsMode.FIXED:
                assert params_profile is not None
                req.set_explicit_he_config_requirement(config_requirement(h, params_profile.params))
            profile = h.HeModel.compile(plain, req)
        except Exception as exc:
            raise CompileError(f"HElayers compile failed: {type(exc).__name__}: {exc}") from exc
        if profile is None:
            raise CompileError("HElayers found no feasible configuration")
        compile_s = time.perf_counter() - start

        start = time.perf_counter()
        context = h.HeModel.create_context(profile)
        keygen_s = time.perf_counter() - start
        model = h.NeuralNet(context)
        model.encode(plain, profile)  # plaintext weights

        info = _profile_json(profile)
        conf = info["he_conf_req"]
        functions = info.get("public_functions", {})
        try:
            chain = [int(q).bit_length() for q in context.get_modulus_chain()]
        except RuntimeError:  # not implemented by every backend (e.g. Lattigo)
            chain = []
        slots = int(conf["num_slots"])
        params = None
        if chain:
            params = CKKSParams(
                log_n=(2 * slots).bit_length() - 1,
                log_q=chain,
                log_p=[],
                log_scale=int(conf["fractional_part_precision"]),
            )
        reported = {
            "N": 2 * slots,
            "log_n": (2 * slots).bit_length() - 1,
            "mul_depth": int(conf["multiplication_depth"]),
            "scale_bits": int(conf["fractional_part_precision"]),
            "security_level_declared": int(conf["security_level"]),
            "chain_bits": chain,
            "security_note": "HElayers declares 128-bit; the P chain is not exposed",
        }
        return Artifact(
            compiler=self.name,
            benchmark=bench_spec.id,
            backend=backend,
            params_mode=params_mode,
            profile=params_profile.name if params_profile else None,
            workdir=workdir,
            # Without P primes the CKKS security formula would be optimistic: report partially.
            params=None,
            compile_s=compile_s,
            compile_peak_ram_mib=_peak_rss_mib(),
            static_ops=self._mockup_counts(h, plain, profile, impl),
            rot_keys=int(functions.get("num_rotation_steps", 0)) or None,
            backend_version=f"pyhelayers@{h.VERSION}/{context.get_library_name()}",
            metadata={
                "reported_params": {**reported, "min_log_q": sum(chain) if chain else None},
                "q_chain_params": params.model_dump() if params else None,
                "keygen_s": keygen_s,
                "tile_layout": info.get("tile_layout"),
                "model_encrypted": info.get("model_encrypted"),
                "bootstraps": info.get("measures", {}).get("bootstraps"),
            },
            handle={"context": context, "model": model, "impl": impl},
        )

    @staticmethod
    def _mockup_counts(h, plain, profile, impl) -> OpCounts | None:
        """Replay one inference on a MockupContext to count homomorphic operations."""
        try:
            mock_profile = h.HeProfile()
            mock_profile.from_string(profile.to_string())
            mock_profile.set_not_secure_mockup()
            mock = h.HeModel.create_context(mock_profile)
            model = h.NeuralNet(mock)
            model.encode(plain, mock_profile)
            io = model.create_model_io_encoder()
            enc = h.EncryptedData(mock)
            io.encode_encrypt(enc, [np.zeros(impl.INPUT_SHAPE)])
            mock.get_stats_and_clear()
            mock.start_operation_count_track()
            model.predict(h.EncryptedData(mock), enc)
            return parse_mockup_stats(mock.get_stats_and_clear())
        except Exception:  # counting is best effort; the run itself is unaffected
            return None

    def run(self, artifact: Artifact, inputs: np.ndarray, threads: int) -> RawRun:
        h = self._helayers()
        context, model, impl = (artifact.handle[k] for k in ("context", "model", "impl"))
        io = model.create_model_io_encoder()
        timer = PhaseTimer()
        outputs = []
        try:
            for sample in inputs:
                with timer.phase("encrypt_s"):
                    enc = h.EncryptedData(context)
                    io.encode_encrypt(
                        enc, [np.asarray(sample, dtype=np.float64).reshape(impl.INPUT_SHAPE)]
                    )
                with timer.phase("eval_s"):
                    pred = h.EncryptedData(context)
                    model.predict(pred, enc)
                with timer.phase("decrypt_s"):
                    out = io.decrypt_decode_output(pred)
                outputs.append(
                    np.asarray(out, dtype=np.float64).reshape(-1)[: int(np.prod(impl.OUTPUT_SHAPE))]
                )
        except Exception as exc:
            raise ExecutionError(f"HElayers inference failed: {type(exc).__name__}: {exc}") from exc
        n = len(inputs)
        return RawRun(
            outputs=np.stack(outputs),
            timings={
                "keygen_s": artifact.metadata["keygen_s"],
                **{k: v / n for k, v in timer.phases.items()},
            },
            peak_ram_mib=_peak_rss_mib(),
        )
