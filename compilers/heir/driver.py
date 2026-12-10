"""HEIR driver: linalg MLIR front end, Lattigo backend via generated Go code.

Pipeline (mirrors tests/Examples/lattigo/ckks/*/BUILD at the pinned commit):
    heir-opt --annotate-module="backend=lattigo scheme=ckks"
             --torch-linalg-to-ckks=<options> --scheme-to-lattigo
    heir-translate --emit-lattigo --package-name=main
    go build (with runner/main.go.tmpl)
"""

from __future__ import annotations

import json
import os
import re
import shutil
from pathlib import Path

import numpy as np
import yaml

from fhe_dnn_bench import proc
from fhe_dnn_bench.driver_base import Artifact, Capabilities, DriverBase, ParamsMode, RawRun
from fhe_dnn_bench.hardware import thread_env
from fhe_dnn_bench.metrics.keys import KeyInventory
from fhe_dnn_bench.metrics.opcounts import count_lattigo_mlir
from fhe_dnn_bench.params import CKKSParams, ParamProfile, materialize_moduli
from fhe_dnn_bench.spec import BenchSpec
from fhe_dnn_bench.status import CompileError, ExecutionError, UnsupportedError
from fhe_dnn_bench.weights import load_weights

RUNNER_DIR = Path(__file__).resolve().parent / "runner"
HEIR_OPT = os.environ.get("HEIR_OPT", "heir-opt")
HEIR_TRANSLATE = os.environ.get("HEIR_TRANSLATE", "heir-translate")
GO = os.environ.get("GO", "go")
LATTIGO_VERSION = "v6.2.0"  # from go.mod at the pinned HEIR commit

# Before --scheme-to-lattigo: `#ckks.scheme_param<...>`; after: `paramsLiteral = <...>`.
_SCHEME_PARAM = re.compile(r"(?:#ckks\.scheme_param|paramsLiteral\s*=\s*)<([^<>]*)>")
_FIELD = re.compile(r"(\w+)\s*=\s*(\[[^\]]*\]|[^,]+)")
_GALOIS_KEY = re.compile(r"lattigo\.rlwe\.gen_galois_key\b")


def go_name(func: str) -> str:
    """HEIR's Lattigo emitter capitalizes the first letter of exported functions."""
    return func[:1].upper() + func[1:]


def parameter_file(params: CKKSParams) -> dict:
    """HEIR --parameter-file schema.

    See tests/Transforms/generate_param_ckks/custom_params.yaml upstream.
    """
    q, p = materialize_moduli(params)
    return {
        "logN": params.log_n,
        "Q": q,
        "P": p,
        "logDefaultScale": params.log_scale,
        "encryptionType": "pk",
    }


def parse_scheme_params(mlir: str) -> CKKSParams | None:
    """Recover the parameters HEIR selected from the emitted IR."""
    match = _SCHEME_PARAM.search(mlir)
    if not match:
        return None
    fields = {k: v.strip() for k, v in _FIELD.findall(match.group(1))}

    def primes(key: str) -> list[int]:
        body = fields.get(key, "[]").strip("[]")
        return [int(x) for x in body.split(",") if x.strip()]

    q, p = primes("Q"), primes("P")
    if not q:
        return None
    return CKKSParams(
        log_n=int(fields["logN"]),
        log_q=[x.bit_length() for x in q],
        log_p=[x.bit_length() for x in p],
        log_scale=int(fields.get("logDefaultScale", max(x.bit_length() for x in q))),
    )


class Driver(DriverBase):
    name = "heir"

    def capabilities(self) -> Capabilities:
        return Capabilities(
            backends=("lattigo",),
            params_modes=(ParamsMode.AUTO, ParamsMode.FIXED),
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
        for tool in (HEIR_OPT, HEIR_TRANSLATE, GO):
            if shutil.which(tool) is None:
                raise UnsupportedError(f"'{tool}' not found; run inside the heir image")
        impl = self.load_implementation(bench_spec)
        tag = f"{params_profile.name if params_profile else 'auto'}-{backend}"
        workdir = self.artifact_dir(bench_spec, tag)
        src = workdir / "input.mlir"
        src.write_text(impl.emit_mlir(load_weights(bench_spec)))

        pipeline_opts = [f"min-slot-count={impl.MIN_SLOT_COUNT}"]
        if params_mode is ParamsMode.FIXED:
            assert params_profile is not None
            if params_profile.params.bootstrapping is not None:
                raise UnsupportedError("fixed bootstrapping profiles are not wired for HEIR yet")
            param_path = workdir / "params.yaml"
            param_path.write_text(yaml.safe_dump(parameter_file(params_profile.params)))
            pipeline_opts.append(f"parameter-file={param_path}")

        lowered = workdir / "lowered.mlir"
        opt = proc.run(
            [
                HEIR_OPT,
                "--annotate-module=backend=lattigo scheme=ckks",
                f"--torch-linalg-to-ckks={' '.join(pipeline_opts)}",
                "--scheme-to-lattigo",
                str(src),
                "-o",
                str(lowered),
            ],
            cwd=workdir,
            timeout_s=self.timeout_s,
        ).check(CompileError, "heir-opt")
        translate = proc.run(
            [
                HEIR_TRANSLATE,
                "--emit-lattigo",
                "--package-name=main",
                str(lowered),
                "-o",
                str(workdir / "generated.go"),
            ],
            cwd=workdir,
            timeout_s=self.timeout_s,
        ).check(CompileError, "heir-translate")

        func = go_name(impl.FUNC_NAME)
        (workdir / "main.go").write_text(
            (RUNNER_DIR / "main.go.tmpl").read_text().replace("{{FUNC}}", func)
        )
        go_mod = (RUNNER_DIR / "go.mod.tmpl").read_text()
        # Optional extra directives (e.g. `replace` lines for offline or mirrored builds).
        extra = os.environ.get("FHE_BENCH_GO_MOD_APPEND")
        if extra:
            go_mod += "\n" + Path(extra).read_text()
        (workdir / "go.mod").write_text(go_mod)
        # Reuse HEIR's go.sum so the build resolves from the image's module cache.
        heir_go_sum = Path(os.environ.get("HEIR_GO_SUM", self.src_dir / "go.sum"))
        if heir_go_sum.is_file():
            shutil.copyfile(heir_go_sum, workdir / "go.sum")
        build = proc.run(
            [GO, "build", "-o", "bench", "."],
            cwd=workdir,
            env={"GOFLAGS": "-mod=mod", "CGO_ENABLED": "0"},
            timeout_s=self.timeout_s,
        ).check(CompileError, "go build")

        text = lowered.read_text()
        params = parse_scheme_params(text) or (params_profile.params if params_profile else None)
        galois = len(_GALOIS_KEY.findall(text))
        return Artifact(
            compiler=self.name,
            benchmark=bench_spec.id,
            backend=backend,
            params_mode=params_mode,
            profile=params_profile.name if params_profile else None,
            workdir=workdir,
            params=params,
            compile_s=opt.elapsed_s + translate.elapsed_s + build.elapsed_s,
            compile_peak_ram_mib=max(
                filter(None, (opt.peak_rss_mib, translate.peak_rss_mib)), default=None
            ),
            static_ops=count_lattigo_mlir(text),
            rot_keys=galois,
            backend_version=f"lattigo@{LATTIGO_VERSION}",
            metadata={
                "heir_opt_s": opt.elapsed_s,
                "heir_translate_s": translate.elapsed_s,
                "go_build_s": build.elapsed_s,
                "pipeline_options": pipeline_opts,
                "rotation_keys_source": "static count of lattigo.rlwe.gen_galois_key",
            },
        )

    def run(self, artifact: Artifact, inputs: np.ndarray, threads: int) -> RawRun:
        workdir = artifact.workdir
        flat = [np.asarray(x, dtype=np.float32).reshape(-1).tolist() for x in inputs]
        (workdir / "inputs.json").write_text(json.dumps(flat))
        result = proc.run(
            [str(workdir / "bench"), "--inputs", "inputs.json", "--out", "outputs.json"],
            cwd=workdir,
            env=thread_env(threads),
            timeout_s=self.timeout_s,
        ).check(ExecutionError, "HEIR benchmark binary")
        report = json.loads((workdir / "outputs.json").read_text())
        return RawRun(
            outputs=np.asarray(report["outputs"], dtype=np.float64),
            timings={k: report[k] for k in ("keygen_s", "encrypt_s", "eval_s", "decrypt_s")},
            keys=KeyInventory(relin=1, rotation=artifact.rot_keys or 0),
            peak_ram_mib=result.peak_rss_mib,
            log=result.stderr[-2000:],
        )
