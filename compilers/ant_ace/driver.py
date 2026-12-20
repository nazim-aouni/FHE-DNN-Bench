"""ANT-ACE driver: ONNX front end, ANT CKKS runtime (C), compiled through the ACE build tree.

Flow (mirrors scripts/build_resnet20_cifar10.sh at the pinned commit):
    fhe_cmplr <model>.onnx [-CKKS:...]   -> <model>.onnx.c
    copy into fhe-cmplr/rtlib/ant/dataset as <exe>.cxx + .inc, then make <exe>
    in the runtime's build tree (release/rtlib/build)
"""

from __future__ import annotations

import fcntl
import json
import math
import os
import re
import shutil
from pathlib import Path

import numpy as np

from fhe_dnn_bench import proc
from fhe_dnn_bench.driver_base import Artifact, Capabilities, DriverBase, ParamsMode, RawRun
from fhe_dnn_bench.hardware import thread_env
from fhe_dnn_bench.metrics.opcounts import count_ant_ace_c
from fhe_dnn_bench.params import ParamProfile
from fhe_dnn_bench.spec import BenchSpec
from fhe_dnn_bench.status import CompileError, ExecutionError, UnsupportedError
from fhe_dnn_bench.weights import load_weights

# The code lives in compilers/ant_ace/src (unpacked by compilers/unpack_sources.sh);
# /app is its place in the Docker image.
_SRC = Path(__file__).resolve().parent / "src"
ACE_ROOT = Path(os.environ.get("ACE_ROOT", _SRC if (_SRC / "fhe-cmplr").is_dir() else "/app"))
ACE_BUILD = Path(os.environ.get("ACE_BUILD", ACE_ROOT / "release"))
# The C runtime is an ExternalProject with its own build tree (cmake/fhe_rtlib.cmake).
RTLIB_BUILD = Path(os.environ.get("ACE_RTLIB_BUILD", ACE_BUILD / "rtlib" / "build"))
DATASET_DIR = ACE_ROOT / "fhe-cmplr" / "rtlib" / "ant" / "dataset"
RUNNER_DIR = Path(__file__).resolve().parent / "runner"

# CKKS_PARAMS initializer in generated code (field order from rtlib/include/common/common.h).
_PARAMS = re.compile(
    r"CKKS_PARAMS\s+\w+\s*=\s*\{\s*(\w+),\s*(\d+),\s*(\d+),\s*(\d+),\s*(\d+),\s*(\d+),"
    r"\s*(\d+),\s*(\d+),\s*(\d+),\s*(\d+),\s*\{([^}]*)\}",
    re.S,
)


def parse_context_params(c_code: str) -> dict | None:
    """Parameters ANT-ACE selected, as written into Get_context_params()."""
    m = _PARAMS.search(c_code)
    if not m:
        return None
    rot_idxs = [int(x) for x in m.group(11).replace("\n", " ").split(",") if x.strip()]
    n = int(m.group(2))
    return {
        "provider": m.group(1),
        "N": n,
        "log_n": int(math.log2(n)),
        "sec_level": int(m.group(3)),
        "mul_depth": int(m.group(4)),
        "input_level": int(m.group(5)),
        "first_mod_bits": int(m.group(6)),
        "scale_bits": int(m.group(7)),
        "num_q_parts": int(m.group(8)),
        "h": int(m.group(9)),
        "num_rot_idx": int(m.group(10)),
        "rot_idxs": rot_idxs,
        # Lower bound on log Q (the P primes are not visible in generated code).
        "min_log_q": int(m.group(6)) + int(m.group(4)) * int(m.group(7)),
    }


# ReSBM, ANT-ACE's region-based scale and bootstrap management (CGO'25, option
# `rgn_scl_bts_mng` of fhe-cmplr/ckks/config/option.yml). ANT-ACE places bootstraps
# around the activations it approximates itself (ONNX Relu); our graphs carry the
# activations as explicit polynomials (Orion's), and without this option ANT-ACE
# inserts no bootstrap at all (ResNet-20: multiplicative depth 220 instead of 29).
RESBM = "sbm"


def ckks_options(profile: ParamProfile | None, poly_deg: int | None = None) -> str:
    """Ring degree, q0 bits, scale bits and Hamming weight can be fixed; the chain cannot.

    Option names are those of fhe-cmplr/ckks/config/option.yml at the pinned commit
    (the upstream build scripts still use the older `sk_hw`). Without a profile
    (params auto) ANT-ACE chooses the parameters itself.
    """
    opts = []
    if profile is not None:
        p = profile.params
        # poly_deg: the profile's N, or the larger N that ANT-ACE asked for (see
        # Driver.compile and NEEDED_N).
        opts = [f"poly_deg={poly_deg or p.n}", f"q0={p.log_q[0]}", f"sf={p.log_scale}"]
        if p.secret_hamming_weight is not None:
            opts.append(f"hw={p.secret_hamming_weight}")
    return "-CKKS:" + ":".join([*opts, RESBM])


# Ring degree (user's decision, corrections.md #20): N is ANT-ACE's own requirement, never
# below the profile's N (Orion's 2^16). ANT-ACE sizes N from its longest vector only
# (N/2 slots, vector2sihe_lower.cxx); its security option is not used on the ONNX path,
# so N is not left to it alone (tiny graphs would get N = 2^7). A given poly_deg below its
# requirement only draws a warning in the trace file and is used anyway; the driver then
# compiles again with the N it asked for.
NEEDED_N = re.compile(r"poly_deg\(N\) must be >= (\d+)")


class Driver(DriverBase):
    name = "ant_ace"

    def capabilities(self) -> Capabilities:
        return Capabilities(
            backends=("ant",),
            params_modes=(ParamsMode.AUTO, ParamsMode.FIXED),
            schemes=("ckks",),
            gpu=False,  # GPU backends belong to the separate GPU track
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
        cmplr = ACE_BUILD / "driver" / "fhe_cmplr"
        if not cmplr.is_file():
            raise UnsupportedError(
                f"ANT-ACE compiler not found at {cmplr} (set ACE_ROOT/ACE_BUILD)"
            )
        impl = self.load_implementation(bench_spec)
        tag = f"{params_profile.name if params_profile else 'auto'}-{backend}"
        workdir = self.artifact_dir(bench_spec, tag)
        exe = re.sub(r"\W", "_", f"fdb_{bench_spec.id}_{tag}")
        onnx_path = impl.export(load_weights(bench_spec), workdir / f"{exe}.onnx")

        c_file = workdir / f"{onnx_path.name}.c"
        trace = workdir / f"{onnx_path.stem}.t"
        poly_deg, sizing = None, None
        while True:
            args = [str(cmplr), str(onnx_path)]
            if params_mode is ParamsMode.FIXED:
                assert params_profile is not None
                args.append(ckks_options(params_profile, poly_deg))
            else:
                args.append(ckks_options(None))
            for f in (c_file, trace):
                f.unlink(missing_ok=True)
            gen = proc.run(args, cwd=workdir, timeout_s=self.timeout_s).check(
                CompileError, "fhe_cmplr"
            )
            if not c_file.is_file():
                raise CompileError(f"fhe_cmplr produced no {c_file.name}", log=gen.stdout[-4000:])
            m = NEEDED_N.search(trace.read_text(errors="replace")) if trace.is_file() else None
            if params_mode is not ParamsMode.FIXED or m is None or poly_deg is not None:
                break
            # ANT-ACE needs a larger ring than the profile's: compile again with it. The
            # first compile only sized N; its time is kept apart (metadata), not in compile_s.
            sizing = {"profile_N": params_profile.params.n, "needed_N": int(m.group(1)),
                      "sizing_compile_s": gen.elapsed_s}
            poly_deg = int(m.group(1))

        # Build against the runtime the same way the upstream dataset programs are built.
        # Jobs on other nodes share this build tree: serialize the reconfigure and make.
        lock = (RTLIB_BUILD / ".fdb_build.lock").open("w")
        fcntl.flock(lock, fcntl.LOCK_EX)
        try:
            configure, build = self._build_runtime(exe, c_file)
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)
            lock.close()
        shutil.copy2(RTLIB_BUILD / "dataset" / exe, workdir / "bench")
        return self._artifact(
            bench_spec,
            params_mode,
            params_profile,
            backend,
            workdir,
            impl,
            c_file,
            gen,
            configure,
            build,
            sizing,
        )

    def _build_runtime(self, exe: str, c_file: Path):
        shutil.copyfile(RUNNER_DIR / "bench_main.inc", DATASET_DIR / "fdb_bench_main.inc")
        shutil.copyfile(c_file, DATASET_DIR / f"{exe}.onnx.inc")
        (DATASET_DIR / f"{exe}.cxx").write_text(
            f'#include "fdb_bench_main.inc"\n#include "{exe}.onnx.inc"\n'
        )
        configure = proc.run(["cmake", "."], cwd=RTLIB_BUILD, timeout_s=self.timeout_s).check(
            CompileError, "cmake reconfigure (rtlib)"
        )
        build = proc.run(["make", exe], cwd=RTLIB_BUILD, timeout_s=self.timeout_s).check(
            CompileError, f"make {exe}"
        )
        return configure, build

    def _artifact(
        self,
        bench_spec,
        params_mode,
        params_profile,
        backend,
        workdir,
        impl,
        c_file,
        gen,
        configure,
        build,
        sizing=None,
    ) -> Artifact:
        code = c_file.read_text()
        reported = parse_context_params(code)
        return Artifact(
            compiler=self.name,
            benchmark=bench_spec.id,
            backend=backend,
            params_mode=params_mode,
            profile=params_profile.name if params_profile else None,
            workdir=workdir,
            params=None,  # the P chain is not visible in generated code; see metadata
            compile_s=gen.elapsed_s + configure.elapsed_s + build.elapsed_s,
            compile_peak_ram_mib=gen.peak_rss_mib,
            static_ops=count_ant_ace_c(code),
            rot_keys=len(set(reported["rot_idxs"]) - {0}) if reported else None,
            backend_version="ant-rtlib@pinned",
            metadata={
                "reported_params": reported,
                "poly_deg_raised": sizing,
                "fhe_cmplr_s": gen.elapsed_s,
                "c_build_s": configure.elapsed_s + build.elapsed_s,
                "tensor_nchw": list(impl.TENSOR_NCHW),
                "output_len": int(np.prod(impl.OUTPUT_SHAPE)),
            },
        )

    def run(self, artifact: Artifact, inputs: np.ndarray, threads: int) -> RawRun:
        workdir = artifact.workdir
        n, c, h, w = artifact.metadata["tensor_nchw"]
        lines = [f"{len(inputs)} {n} {c} {h} {w}"]
        lines += [
            " ".join(f"{v:.17g}" for v in np.asarray(x, dtype=np.float64).reshape(-1))
            for x in inputs
        ]
        (workdir / "inputs.txt").write_text("\n".join(lines) + "\n")
        result = proc.run(
            [
                str(workdir / "bench"),
                "inputs.txt",
                "report.json",
                str(artifact.metadata["output_len"]),
            ],
            cwd=workdir,
            env=thread_env(threads),
            timeout_s=self.timeout_s,
        ).check(ExecutionError, "ANT-ACE benchmark binary")
        report = json.loads((workdir / "report.json").read_text())
        samples = report["samples"]
        k = len(samples)
        return RawRun(
            outputs=np.asarray([s["y"] for s in samples], dtype=np.float64),
            timings={
                "keygen_s": report["keygen_s"],
                "encrypt_s": sum(s["encrypt_s"] for s in samples) / k,
                "eval_s": sum(s["eval_s"] for s in samples) / k,
                "decrypt_s": sum(s["decrypt_s"] for s in samples) / k,
            },
            keys=None,  # key memory needs the P chain, which ANT-ACE does not expose
            peak_ram_mib=result.peak_rss_mib,
            log=result.stdout[-2000:],
        )
