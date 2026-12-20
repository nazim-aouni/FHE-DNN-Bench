"""Orbit driver: DaCapo front end -> Orbit's ILP placement (Gurobi) -> Orbit's Lattigo runtime.

Orbit (Zhou et al., USENIX Security 2026) compiles MLIR traced by DaCapo's Python front
end; it places bootstraps and rescales by integer linear programming, and its patched
Lattigo "lowering" runtime executes the result. Flow for one benchmark:

1. frontend/trace_orbit.py writes the network (the shared model graph, BatchNorm folded,
   Orion's activation polynomials) as an MPCB program and traces it with Hecate:
   <name>.mlir and <name>_hecate.cst. Before tracing, the program is run on unencrypted
   tensors at the candidate slot counts and compared with the graph's own reference; the
   first slot count whose emulation is exact is used (MPCB's packing has gaps with
   several ciphertexts per feature map, e.g. pooling).
2. scripts/optimizer/orbit/optimizer.py (Gurobi) -> orbit.mlir, with the profiled cost
   model of that slot count, generated once with Orbit's cost_model_gen.go if missing.
3. backend/lattigo/lowering/fhe_binary executes orbit.mlir on each packed input.

Parameters: Orbit's runtime fixes its own modulus chain (q0 55 bits, 51-bit primes, 3 P
primes, Lattigo's default bootstrapping). From the profile only the ring size is taken
(N = 2^log_n, slots N/2), doubled once if MPCB's packing needs it; L_bts = 16 and the
waterline scale S_w = 40 are Orbit's base configuration.

Environment: ORBIT_ROOT (the Orbit checkout, backend and frontend built),
ORBIT_FRONTEND_PY (Python of the DaCapo front-end environment; default: this Python),
HECATE (the patched DaCapo tree with build/), ORBIT_THREADS (Gurobi threads, default 8),
GRB_LICENSE_FILE (an unrestricted Gurobi licence: the partitions of Orion's degree-127
SiLU and composite ReLU exceed the size-limited licence bundled with gurobipy).
"""

from __future__ import annotations

import fcntl
import json
import math
import os
import re
import shutil
import sys
from collections import Counter
from pathlib import Path

import numpy as np

from fhe_dnn_bench import proc
from fhe_dnn_bench.driver_base import Artifact, Capabilities, DriverBase, ParamsMode, RawRun
from fhe_dnn_bench.hardware import thread_env
from fhe_dnn_bench.metrics.opcounts import Op, OpCounts
from fhe_dnn_bench.models import build_graph, transforms
from fhe_dnn_bench.models.orion_graph import _graph_to_json
from fhe_dnn_bench.models.reference import forward
from fhe_dnn_bench.params import ParamProfile
from fhe_dnn_bench.spec import BenchSpec, find_spec
from fhe_dnn_bench.status import CompileError, ExecutionError, UnsupportedError
from fhe_dnn_bench.weights import generate_inputs, load_weights

# The code lives in compilers/orbit/src (unpacked by compilers/unpack_sources.sh);
# /opt/orbit is its place in the Docker image.
_SRC = Path(__file__).resolve().parent / "src"
_DEFAULT_ROOT = _SRC if (_SRC / "backend").is_dir() else Path("/opt/orbit")
ORBIT_ROOT = Path(os.environ.get("ORBIT_ROOT", _DEFAULT_ROOT))
FRONTEND_PY = os.environ.get("ORBIT_FRONTEND_PY", sys.executable)
TRACE = Path(__file__).resolve().parent / "frontend" / "trace_orbit.py"
LOWERING = ORBIT_ROOT / "backend" / "lattigo" / "lowering"
COST_GEN = ORBIT_ROOT / "backend" / "lattigo" / "cost_model"
LM, SW, BTS_LB = 16, 40, 3
MAX_SLOTS = 1 << 16
_RUNTIME = re.compile(r"^Runtime:\s*([0-9.eE+-]+)\s*sec", re.M)
_EARTH = re.compile(r'"earth\.(\w+)"')


def _last_json(text: str) -> dict | list:
    for line in reversed(text.strip().splitlines()):
        line = line.strip()
        if line.startswith(("{", "[")):
            return json.loads(line)
    raise ValueError("no JSON line in output")


def count_orbit_mlir(text: str) -> OpCounts:
    """Static counts of the optimized earth-dialect program."""
    counts = OpCounts(source="static:orbit-mlir")
    ops = Counter(_EARTH.findall(text))
    counts.add(Op.ROTATE, ops["rotate"])
    counts.add(Op.ADD, ops["add"] + ops["sub"] + ops["negate"])
    counts.add(Op.RESCALE, ops["rescale"])
    counts.add(Op.MOD_DROP, ops["modswitch"])
    counts.add(Op.BOOTSTRAP, ops["bootstrap"])
    # earth.mul covers ct x ct and ct x pt; constants are separate "earth.constant" values.
    counts.add(Op.CTCT_MUL, ops["mul"])
    counts.total["upscale"] = ops["upscale"]
    return counts


def gurobi_unrestricted() -> bool:
    """True if Gurobi can solve a model beyond the size-limited licence (2000 variables)."""
    code = (
        "import gurobipy as gp\n"
        "m=gp.Model(); m.Params.OutputFlag=0; x=m.addVars(2500)\n"
        "m.setObjective(gp.quicksum(x.values())); m.optimize()\n"
    )
    res = proc.run([sys.executable, "-c", code], timeout_s=300)
    return res.returncode == 0


class Driver(DriverBase):
    name = "orbit"

    def capabilities(self) -> Capabilities:
        return Capabilities(
            backends=("lattigo",),
            params_modes=(ParamsMode.FIXED,),
            schemes=("ckks",),
            static_op_counts=True,
        )

    # -- helpers -------------------------------------------------------------------

    def _front(self, *args: str, cwd: Path) -> proc.ProcResult:
        env = {"ORBIT_ROOT": str(ORBIT_ROOT)}
        if "HECATE" in os.environ:
            env["HECATE"] = os.environ["HECATE"]
        return proc.run(
            [FRONTEND_PY, str(TRACE), *args], cwd=cwd, env=env, timeout_s=self.timeout_s
        )

    def _cost_model(self, slots: int) -> Path:
        k = slots // 1024
        name = f"profiled_LATTIGONEW_CPU{k}k_{BTS_LB}_{LM}.json"
        dest = ORBIT_ROOT / "cost_models" / name
        if dest.exists():
            return dest
        # Generated once per slot count with Orbit's own profiler; concurrent jobs wait.
        lock = (ORBIT_ROOT / "cost_models" / f".{name}.lock").open("w")
        fcntl.flock(lock, fcntl.LOCK_EX)
        try:
            if not dest.exists():
                gen = proc.run(
                    ["go", "run", ".", "-n", str(k), "-btsLb", str(BTS_LB), "-btsUb", str(LM)],
                    cwd=COST_GEN,
                    timeout_s=self.timeout_s,
                ).check(CompileError, "Orbit cost_model_gen")
                del gen
                shutil.move(str(COST_GEN / name), dest)
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)
            lock.close()
        return dest

    def _choose_slots(
        self, workdir: Path, graph, params, inputs: np.ndarray, start: int
    ) -> tuple[int, list]:
        """Smallest slot count whose unencrypted MPCB emulation reproduces the graph."""
        ref = forward(graph, params, inputs[:1]).reshape(-1)
        tried = []
        slots = start
        while slots <= MAX_SLOTS:
            res = self._front(
                "plain",
                "--net",
                "net.npz",
                "--slots",
                str(slots),
                "--inputs",
                "inputs1.npy",
                "--out-len",
                str(ref.size),
                cwd=workdir,
            )
            out = _last_json(res.stdout) if res.stdout.strip() else {}
            if isinstance(out, dict):
                if out.get("supported") is False:
                    raise UnsupportedError(f"orbit (MPCB packing): {out['reason']}")
                raise CompileError(
                    f"front-end emulation failed at {slots} slots", log=res.stderr[-3000:]
                )
            y = np.asarray(out[0], dtype=np.float64)
            err = float(np.max(np.abs(y - ref))) if np.all(np.isfinite(y)) else math.inf
            tol = 1e-6 * max(1.0, float(np.max(np.abs(ref))))
            tried.append({"slots": slots, "max_abs_err": err})
            if err <= tol:
                return slots, tried
            slots *= 2
        raise UnsupportedError(
            f"orbit (MPCB packing): no slot count up to {MAX_SLOTS} reproduces the network "
            f"exactly (emulation errors {tried}); MPCB handles only some multi-ciphertext layers"
        )

    # -- compile / run -------------------------------------------------------------

    def compile(
        self,
        bench_spec: BenchSpec,
        params_mode: ParamsMode,
        params_profile: ParamProfile | None,
        backend: str,
    ) -> Artifact:
        if not (LOWERING / "fhe_binary").is_file():
            raise UnsupportedError(
                f"Orbit runtime not found at {LOWERING}/fhe_binary (set ORBIT_ROOT)"
            )
        if params_profile is None:
            raise UnsupportedError("orbit: a fixed profile gives the ring size")
        if not gurobi_unrestricted():
            raise CompileError(
                "Gurobi has only the size-limited licence; Orbit's partitions for Orion's "
                "activation polynomials need an unrestricted one (set GRB_LICENSE_FILE)"
            )
        tag = f"{params_profile.name}-{backend}"
        workdir = self.artifact_dir(bench_spec, tag)
        graph, params = transforms.fold_batchnorm(build_graph(bench_spec), load_weights(bench_spec))
        np.savez(
            workdir / "net.npz",
            graph_json=np.asarray(_graph_to_json(graph)),
            **{f"p/{k}": np.asarray(v, dtype=np.float64) for k, v in params.items()},
        )
        inputs = generate_inputs(bench_spec)
        np.save(workdir / "inputs.npy", inputs)
        np.save(workdir / "inputs1.npy", inputs[:1])

        res = self._front("check", "--net", "net.npz", "--slots", "1024", cwd=workdir)
        out = _last_json(res.stdout) if res.stdout.strip() else {}
        if isinstance(out, dict) and out.get("supported") is False:
            raise UnsupportedError(f"orbit (MPCB packing): {out['reason']}")

        slots, tried = self._choose_slots(
            workdir, graph, params, inputs, 1 << (params_profile.params.log_n - 1)
        )
        exe = re.sub(r"\W", "_", bench_spec.id)
        front = workdir / "front"
        if front.exists():
            shutil.rmtree(front)
        tr = self._front(
            "trace",
            "--net",
            "net.npz",
            "--slots",
            str(slots),
            "--out",
            "front",
            "--name",
            exe,
            cwd=workdir,
        ).check(CompileError, "DaCapo front end (trace)")
        paths = _last_json(tr.stdout)
        mlir, cst = workdir / paths["mlir"], workdir / paths["cst"]
        self._front(
            "input",
            "--net",
            "net.npz",
            "--slots",
            str(slots),
            "--inputs",
            "inputs.npy",
            "--out",
            ".",
            cwd=workdir,
        ).check(CompileError, "DaCapo front end (inputs)")

        cost = self._cost_model(slots)
        opt_out = workdir / "orbit.mlir"
        opt = proc.run(
            [
                sys.executable,
                "-u",
                "-m",
                "scripts.optimizer.orbit.optimizer",
                "--inputfile",
                str(mlir),
                "--outputfile",
                str(opt_out),
                "--costjson",
                str(cost),
                "--maxlevel",
                str(LM),
                "--waterscale",
                str(SW),
                "--threads",
                os.environ.get("ORBIT_THREADS", "8"),
            ],
            cwd=ORBIT_ROOT,
            timeout_s=self.timeout_s,
        ).check(CompileError, "Orbit optimizer")
        if not opt_out.is_file():
            raise CompileError("Orbit wrote no optimized MLIR", log=opt.stdout[-4000:])
        code = opt_out.read_text()
        static = count_orbit_mlir(code)
        n = 2 * slots
        rots = {int(m) for m in re.findall(r"offset = array<i64: (-?\d+)>", code)} - {0}
        return Artifact(
            compiler=self.name,
            benchmark=bench_spec.id,
            backend=backend,
            params_mode=params_mode,
            profile=params_profile.name,
            workdir=workdir,
            params=None,  # Orbit's runtime fixes its chain; see metadata
            compile_s=tr.elapsed_s + opt.elapsed_s,
            compile_peak_ram_mib=max(tr.peak_rss_mib or 0, opt.peak_rss_mib or 0) or None,
            static_ops=static,
            rot_keys=len(rots),
            backend_version="lattigo (Orbit's pinned commit, patched lowering)",
            metadata={
                "slots": slots,
                "N": n,
                "log_n": int(math.log2(n)),
                "profile_log_n": params_profile.params.log_n,
                "slot_search": tried,
                "orbit_params": {
                    "q0_bits": 55,
                    "q_bits": 51,
                    "log_p": [61, 61, 61],
                    "L_bts": LM,
                    "bts_min_level": BTS_LB,
                    "waterline_scale": SW,
                },
                "cost_model": cost.name,
                "bootstraps_placed": static.total.get(Op.BOOTSTRAP.value, 0),
                "front_s": tr.elapsed_s,
                "optimizer_s": opt.elapsed_s,
                "mlir": str(opt_out),
                "cst": str(cst),
                "output_len": int(np.prod(graph.output_shape)),
                "activations": "Orion's (cheb SiLU degree 127, minimax-composite ReLU)",
            },
        )

    def run(self, artifact: Artifact, inputs: np.ndarray, threads: int) -> RawRun:
        spec = find_spec(artifact.benchmark)
        spec_inputs = generate_inputs(spec)
        if spec_inputs.shape != inputs.shape or not np.allclose(spec_inputs, inputs):
            raise UnsupportedError("Orbit inputs are packed at compile time from the spec's inputs")
        md, workdir = artifact.metadata, artifact.workdir
        outputs, evals, setups, peak = [], [], [], 0.0
        for i in range(len(inputs)):
            name = f"out{i}.txt"
            res = proc.run(
                [
                    str(LOWERING / "fhe_binary"),
                    "-n",
                    str(md["slots"]),
                    "-maxLevel",
                    str(LM),
                    "-bootstrapMinLevel",
                    str(BTS_LB),
                    "-bootstrapMaxLevel",
                    str(LM),
                    "-mlir",
                    md["mlir"],
                    "-cons",
                    md["cst"],
                    "-input",
                    str(workdir / "inputs" / f"input{i}.txt"),
                    "-output",
                    name,
                ],
                cwd=workdir,
                env=thread_env(threads),
                timeout_s=self.timeout_s,
            ).check(ExecutionError, "Orbit fhe_binary")
            m = _RUNTIME.search(res.stdout)
            if not m:
                raise ExecutionError("fhe_binary printed no Runtime line", log=res.stdout[-3000:])
            vals = (workdir / "outputs" / name).read_text().split()
            y = (
                np.asarray([float(v) for v in vals[1:]], dtype=np.float64)[: md["output_len"]]
                * 32.0
            )
            outputs.append(y)
            evals.append(float(m.group(1)))
            setups.append(max(res.elapsed_s - float(m.group(1)), 0.0))
            peak = max(peak, res.peak_rss_mib or 0.0)
        k = len(evals)
        return RawRun(
            outputs=np.asarray(outputs),
            timings={"eval_s": sum(evals) / k, "keygen_s": sum(setups) / k},
            peak_ram_mib=peak or None,
            log=res.stdout[-2000:],
        )
