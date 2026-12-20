"""Orion Table 2 on the other compilers: activation kinds, sweeps and job lists."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml
from numpy.polynomial import chebyshev

from fhe_dnn_bench.models import activations as act
from fhe_dnn_bench.models.orion_graph import sign_polys
from fhe_dnn_bench.orchestrate import expand_sweep, load_sweep, precheck
from fhe_dnn_bench.spec import iter_specs

REPO = Path(__file__).resolve().parents[1]
SWEEPS = {
    "small": REPO / "configs/sweeps/table2-others-small.yaml",
    "large": REPO / "configs/sweeps/table2-others-large.yaml",
}
ORION = REPO / "configs/sweeps/orion-table2.yaml"


def test_cheb_matches_numpy():
    rng = np.random.default_rng(0)
    coeffs = rng.normal(size=32) / np.arange(1, 33)
    x = np.linspace(-3, 3, 101)
    scale, shift = 1 / 3, 0.0
    got = act.activation("cheb", x, act.NumpyOps(), coeffs=act.pack_cheb(scale, shift, coeffs))
    np.testing.assert_allclose(got, chebyshev.chebval(x * scale + shift, coeffs), atol=1e-10)


def test_orion_relu_pack_roundtrip_and_accuracy():
    polys = sign_polys()
    assert [len(p) - 1 for p in polys] == [15, 15, 27]
    packed = act.pack_orion_relu(0.25, polys)
    inv, back = act.unpack_orion_relu(packed)
    assert inv == 0.25 and all(np.array_equal(a, b) for a, b in zip(polys, back, strict=True))
    x = np.linspace(-4, 4, 2001)
    relu = act.activation("orion_relu", x, act.NumpyOps(), coeffs=packed)
    assert np.max(np.abs(relu - np.maximum(x, 0))) < 4 * 3.6e-4 * 4


def test_sweeps_cover_orion_rows():
    orion = yaml.safe_load(ORION.read_text())
    small = yaml.safe_load(SWEEPS["small"].read_text())
    large = yaml.safe_load(SWEEPS["large"].read_text())
    assert set(small["benchmarks"]) | set(large["benchmarks"]) == set(orion["benchmarks"])
    assert set(small["benchmarks"]) == {"t2_mlp_mnist", "t2_lola_mnist", "t2_lenet5_mnist"}
    ids = {s.id for s in iter_specs()}
    for sw in (small, large):
        assert sw["compilers"] == ["ant_ace", "fhelipe", "orbit"]
        assert set(sw["slurm_mem"]) - {"default"} <= ids
    # Same memory as Orion's rows, except ImageNet (Orion kept its keys on disk there).
    for bench, mem in large["slurm_mem"].items():
        if "imagenet" not in bench:
            assert mem == orion["slurm_mem"][bench], bench
    for mem in small["slurm_mem"].values():
        assert int(mem.rstrip("G")) <= 96


@pytest.mark.parametrize("which", ["small", "large"])
def test_orbit_skips_unsupported_rows(which):
    jobs = expand_sweep(load_sweep(SWEEPS[which]))
    skipped = {(j.compiler, j.bench) for j in jobs if precheck(j)}
    if which == "small":
        orbit = {("orbit", b) for b in ("t2_mlp_mnist", "t2_lola_mnist", "t2_lenet5_mnist")}
        assert skipped == orbit | {("ant_ace", "t2_mlp_mnist")}
    else:
        assert skipped == {
            ("orbit", "t2_mobilenet_tiny_silu"),
            ("orbit", "t2_resnet34_imagenet_silu"),
            ("orbit", "t2_resnet50_imagenet_silu"),
            ("ant_ace", "t2_resnet50_imagenet_silu"),  # needs sharding (corrections.md #12-13)
        }


def test_list_jobs_prints_memory():
    out = subprocess.run(
        [sys.executable, str(REPO / "scripts/list_jobs.py"), str(SWEEPS["large"])],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.splitlines()
    rows = [line.split("\t") for line in out]
    assert len(rows) == 26 and all(len(r) == 5 for r in rows)
    mem = {(r[2], r[3]): r[4] for r in rows}
    assert mem[("ant_ace", "t2_resnet20_cifar10_relu")] == "200G"
    assert mem[("fhelipe", "t2_vgg16_cifar10_silu")] == "700G"


def test_unsupported_rows_get_remark_records(tmp_path):
    for sweep in SWEEPS.values():
        subprocess.run(
            [
                sys.executable,
                str(REPO / "scripts/list_jobs.py"),
                str(sweep),
                "--record-unsupported",
                str(tmp_path),
            ],
            capture_output=True,
            text=True,
            check=True,
        )
    recs = [json.loads(f.read_text()) for f in (tmp_path / "orbit").glob("*.json")]
    assert len(recs) == 6 and all(r["status"] == "unsupported" for r in recs)
    assert all("Not run." in r["error"] for r in recs)
    assert sorted(f.name.split("__")[1] for f in (tmp_path / "ant_ace").glob("*.json")) == [
        "t2_mlp_mnist",
        "t2_resnet50_imagenet_silu",
    ]
    assert not (tmp_path / "fhelipe").exists()
