from pathlib import Path

import pytest

from fhe_dnn_bench import REPO_ROOT
from fhe_dnn_bench.driver_base import ParamsMode
from fhe_dnn_bench.registry import load_driver_class, load_registry
from fhe_dnn_bench.spec import find_spec
from fhe_dnn_bench.status import UnsupportedError
from fhe_dnn_bench.support import Support, load_support

COMPILERS = load_registry().names()


def test_registry_entries_are_consistent():
    reg = load_registry()
    assert {"orion", "heir", "ant_ace", "fhelipe"} <= set(COMPILERS)
    assert len(COMPILERS) == len(set(COMPILERS))
    deferred = {c.name for c in reg.deferred} | {c.name for c in reg.excluded}
    assert not deferred & set(COMPILERS), "a compiler is both active and deferred/excluded"
    for entry in reg.compilers:
        assert entry.repo_url.startswith("https://github.com/")
        assert (REPO_ROOT / "compilers" / entry.name / "Dockerfile").is_file()


# Compilers whose exact upstream code ships with the repository (compilers/<name>/src,
# unpacked from compilers/<name>/src-archive) instead of a git submodule.
VENDORED = {"ant_ace": "ace-compiler", "fhelipe": "fhelipe", "orbit": "Orbit"}


def test_gitmodules_match_registry():
    text = (REPO_ROOT / ".gitmodules").read_text()
    manifest = (REPO_ROOT / "compilers" / "COMPILERS_MANIFEST.txt").read_text()
    for entry in load_registry().compilers:
        if entry.name in VENDORED:
            assert f"path = compilers/{entry.name}/src" not in text
            assert entry.repo_url in manifest
            archive = REPO_ROOT / "compilers" / entry.name / "src-archive"
            assert (archive / "SHA256SUMS").read_text().split()[
                1
            ] == f"{VENDORED[entry.name]}.tar.xz"
            continue
        assert f"path = compilers/{entry.name}/src" in text
        assert f"url = {entry.repo_url}.git" in text


@pytest.mark.parametrize("name", COMPILERS)
def test_driver_loads_and_reports_capabilities(name):
    driver = load_driver_class(name)()
    caps = driver.capabilities()
    assert caps.backends and caps.params_modes
    entry = load_registry().get(name)
    assert set(caps.backends) <= set(entry.backends)
    assert set(caps.schemes) <= set(entry.schemes)


@pytest.mark.parametrize("name", COMPILERS)
def test_support_matrix_points_to_real_implementations(name):
    support = load_support(REPO_ROOT / "compilers" / name / "support.yaml")
    assert support.compiler == name
    for bench_id, entry in support.benchmarks.items():
        find_spec(bench_id)  # every key is a known benchmark
        if entry.status in (Support.SUPPORTED, Support.PARTIAL):
            impl = REPO_ROOT / "compilers" / name / entry.implementation
            assert impl.is_file(), impl
    if name == "orbit":
        return  # Orbit's front end needs a convolution first: no smoke benchmark (Table 2 only)
    for smoke in ("tiny_mlp", "dot_product"):
        assert support.runnable(smoke)


def test_validate_request_rejects_unsupported_combinations():
    orion = load_driver_class("orion")()
    spec = find_spec("tiny_mlp")
    with pytest.raises(UnsupportedError):
        orion.validate_request(spec, ParamsMode.AUTO, None, "lattigo")
    with pytest.raises(UnsupportedError):
        load_driver_class("heir")().validate_request(spec, ParamsMode.AUTO, None, "seal")
    with pytest.raises(UnsupportedError):
        orion.validate_request(find_spec("rnn_imdb"), ParamsMode.FIXED, None, "lattigo")


def test_driver_name_must_match_folder(tmp_path: Path):
    bad = tmp_path / "x"
    bad.mkdir()
    (bad / "driver.py").write_text(
        "from fhe_dnn_bench.driver_base import DriverBase\n"
        "class Driver(DriverBase):\n    name = 'y'\n"
        "    def capabilities(self): ...\n"
        "    def compile(self, *a): ...\n"
        "    def run(self, *a): ...\n"
    )
    with pytest.raises(ValueError):
        load_driver_class("x", root=tmp_path)
