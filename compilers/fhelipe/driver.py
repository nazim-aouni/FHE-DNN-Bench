"""Fhelipe driver: tensor DSL front end, Lattigo backend via Fhelipe's C++ runtime.

Flow (mirrors scripts/benchmark.py and scripts/run_program.py at the pinned commit):
    python app.py --root R tdf | in-shared
    backend/release/compile --sched_dfg --exe_folder <shared> [params]
    per sample: in-ds, backend-in, encrypt, run, decrypt, fdb-out
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np

from fhe_dnn_bench import proc
from fhe_dnn_bench.driver_base import Artifact, Capabilities, DriverBase, ParamsMode, RawRun
from fhe_dnn_bench.hardware import thread_env
from fhe_dnn_bench.metrics.opcounts import count_fhelipe_df
from fhe_dnn_bench.params import ParamProfile
from fhe_dnn_bench.spec import BenchSpec, find_spec
from fhe_dnn_bench.status import CompileError, ExecutionError, UnsupportedError
from fhe_dnn_bench.weights import generate_inputs

# The code lives in compilers/fhelipe/src (unpacked by compilers/unpack_sources.sh);
# /opt/fhelipe is its place in the Docker image.
_SRC = Path(__file__).resolve().parent / "src"
_DEFAULT_ROOT = _SRC if (_SRC / "backend").is_dir() else Path("/opt/fhelipe")
FHELIPE_ROOT = Path(os.environ.get("FHELIPE_ROOT", _DEFAULT_ROOT))
BIN_DIR = FHELIPE_ROOT / "backend" / "release"

# Compiler defaults from backend/src/include/constants.h at the pinned commit.
DEFAULT_LOG_CHUNK_SIZE = 15
DEFAULT_LOG_SCALE = 50
DEFAULT_USABLE_LEVELS = 13
DEFAULT_BOOTSTRAPPING_PRECISION = 19  # scripts/default_parameters.py


def param_flags(profile: ParamProfile | None) -> list[str]:
    """Fhelipe exposes ring size, log scale and usable levels; moduli are chosen internally."""
    if profile is None:
        return []
    p = profile.params
    return [
        "--log_chunk_size", str(p.log_n - 1),
        "--log_scale", str(p.log_scale),
        "--usable_levels", str(p.levels),
        "--bootstrapping_precision", str(DEFAULT_BOOTSTRAPPING_PRECISION),
    ]  # fmt: skip


def reported_params(profile: ParamProfile | None) -> dict:
    if profile is None:
        log_n, scale, levels = DEFAULT_LOG_CHUNK_SIZE + 1, DEFAULT_LOG_SCALE, DEFAULT_USABLE_LEVELS
    else:
        log_n, scale, levels = profile.params.log_n, profile.params.log_scale, profile.params.levels
    # q0 >= scale, so (levels + 1) * scale is a lower bound on log Q.
    return {
        "N": 1 << log_n,
        "log_n": log_n,
        "scale_bits": scale,
        "mul_depth": levels,
        "min_log_q": (levels + 1) * scale,
    }


def _last_line(text: str) -> str:
    lines = [line for line in text.strip().splitlines() if line.strip()]
    if not lines:
        raise ExecutionError("Fhelipe app printed nothing")
    return lines[-1].strip()


class Driver(DriverBase):
    name = "fhelipe"

    def capabilities(self) -> Capabilities:
        return Capabilities(
            backends=("lattigo",),
            params_modes=(ParamsMode.AUTO, ParamsMode.FIXED),
            schemes=("ckks",),
            gpu=False,
            dynamic_op_counts=False,
            static_op_counts=True,
        )

    def _app(self, spec: BenchSpec) -> Path:
        app = self.implementation_dir(spec) / "app.py"
        if not app.is_file():
            raise UnsupportedError(f"no Fhelipe implementation at {app}")
        return app

    def _app_cmd(self, app: Path, root: Path, *action: str) -> list[str]:
        return [sys.executable, str(app), "--root", str(root), *action]

    @staticmethod
    def _app_env(variant: dict) -> dict[str, str]:
        """Generic apps (benchmarks/fhelipe_graph.py) read the variant from the environment."""
        return {"FHE_BENCH_VARIANT": json.dumps(variant)}

    def compile(
        self,
        bench_spec: BenchSpec,
        params_mode: ParamsMode,
        params_profile: ParamProfile | None,
        backend: str,
    ) -> Artifact:
        compiler = BIN_DIR / "compile"
        if not compiler.is_file():
            raise UnsupportedError(f"Fhelipe compiler not found at {compiler} (set FHELIPE_ROOT)")
        if params_mode is ParamsMode.FIXED and params_profile is None:
            raise UnsupportedError("fixed mode needs a profile")
        profile = params_profile if params_mode is ParamsMode.FIXED else None
        app = self._app(bench_spec)
        tag = f"{profile.name if profile else 'auto'}-{backend}"
        workdir = self.artifact_dir(bench_spec, tag)
        root = workdir / "root"
        env = self._app_env(bench_spec.base_variant)

        tdf = proc.run(self._app_cmd(app, root, "tdf"), env=env, timeout_s=self.timeout_s).check(
            CompileError, "Fhelipe tdf"
        )
        shared = Path(_last_line(tdf.stdout)) / "shared"
        proc.run(self._app_cmd(app, root, "in-shared"), env=env, timeout_s=self.timeout_s).check(
            CompileError, "Fhelipe in-shared"
        )
        flags = param_flags(profile)
        comp = proc.run(
            # No --avoid_writes: like upstream's runnable_compiler_flags, the runtime needs enc.cfg.
            [str(compiler), "--sched_dfg", "--exe_folder", str(shared), *flags],
            timeout_s=self.timeout_s,
        ).check(CompileError, "Fhelipe compile")

        rt_df = shared / "rt.df"
        static = count_fhelipe_df(rt_df.read_text()) if rt_df.is_file() else None
        return Artifact(
            compiler=self.name,
            benchmark=bench_spec.id,
            backend=backend,
            params_mode=params_mode,
            profile=profile.name if profile else None,
            workdir=workdir,
            params=None,  # moduli are chosen inside the Lattigo wrapper; see metadata
            compile_s=tdf.elapsed_s + comp.elapsed_s,
            compile_peak_ram_mib=comp.peak_rss_mib,
            static_ops=static,
            backend_version="lattigo@aws-cppwrapper-lattigo (pinned submodule)",
            metadata={
                "reported_params": reported_params(profile),
                "param_flags": flags,
                "tdf_s": tdf.elapsed_s,
                "backend_compile_s": comp.elapsed_s,
                "app": str(app),
                "root": str(root),
                "datasets_ready": False,
                "variant": dict(bench_spec.base_variant),
                "eval_timing": "process wall time of backend/release/run (includes loading keys)",
            },
        )

    def _prepare_datasets(self, artifact: Artifact, spec_inputs: np.ndarray) -> list[Path]:
        app, root = Path(artifact.metadata["app"]), Path(artifact.metadata["root"])
        env = self._app_env(artifact.metadata["variant"])
        ds_paths = []
        for i in range(len(spec_inputs)):
            ds = proc.run(
                self._app_cmd(app, root, "in-ds", "--ds", str(i)), env=env, timeout_s=self.timeout_s
            )
            ds.check(ExecutionError, "Fhelipe in-ds")
            ds_paths.append(Path(_last_line(ds.stdout)))
            proc.run(
                self._app_cmd(app, root, "backend-in", "--ds", str(i)),
                env=env,
                timeout_s=self.timeout_s,
            ).check(ExecutionError, "Fhelipe backend-in")
        artifact.metadata["datasets"] = [str(p) for p in ds_paths]
        artifact.metadata["datasets_ready"] = True
        return ds_paths

    def run(self, artifact: Artifact, inputs: np.ndarray, threads: int) -> RawRun:
        spec = find_spec(artifact.benchmark)
        variant = artifact.metadata["variant"]
        if variant:
            spec = spec.model_copy(update={"base_variant": {**spec.base_variant, **variant}})
        spec_inputs = generate_inputs(spec)
        if spec_inputs.shape != inputs.shape or not np.allclose(spec_inputs, inputs):
            raise UnsupportedError(
                "Fhelipe apps read inputs from the spec; custom inputs are not wired"
            )
        if artifact.metadata["datasets_ready"]:
            ds_paths = [Path(p) for p in artifact.metadata["datasets"]]
        else:
            ds_paths = self._prepare_datasets(artifact, inputs)

        flags = artifact.metadata["param_flags"]
        env = thread_env(threads)
        totals = {"encrypt_s": 0.0, "eval_s": 0.0, "decrypt_s": 0.0}
        peak = 0.0
        for ds in ds_paths:
            ct = ["--ct_type", "lattigo", "--exe_folder", str(ds)]
            steps = (
                ("encrypt_s", [str(BIN_DIR / "encrypt"), *ct, *flags]),
                ("eval_s", [str(BIN_DIR / "run"), *ct]),
                ("decrypt_s", [str(BIN_DIR / "decrypt"), *ct]),
            )
            for key, cmd in steps:
                res = proc.run(cmd, env=env, timeout_s=self.timeout_s).check(ExecutionError, cmd[0])
                totals[key] += res.elapsed_s
                peak = max(peak, res.peak_rss_mib or 0.0)

        app, root = Path(artifact.metadata["app"]), Path(artifact.metadata["root"])
        out = proc.run(
            self._app_cmd(app, root, "fdb-out"),
            env=self._app_env(variant),
            timeout_s=self.timeout_s,
        )
        out.check(ExecutionError, "Fhelipe fdb-out")
        decoded = json.loads(_last_line(out.stdout))
        outputs = np.asarray([decoded[k] for k in sorted(decoded, key=int)], dtype=np.float64)

        n = len(ds_paths)
        return RawRun(
            outputs=outputs,
            timings={k: v / n for k, v in totals.items()},
            peak_ram_mib=peak or None,
        )
