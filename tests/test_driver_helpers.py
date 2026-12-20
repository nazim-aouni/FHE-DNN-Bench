"""Pure translation helpers of each driver (no compiler installation needed)."""

import importlib.util

from fhe_dnn_bench import REPO_ROOT
from fhe_dnn_bench.params import load_profile


def _module(name):
    path = REPO_ROOT / "compilers" / name / "driver.py"
    spec = importlib.util.spec_from_file_location(f"test_driver_{name}", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_orion_config_translation():
    orion = _module("orion")
    cfg = orion.orion_config(load_profile("P-small").params, "lattigo")
    assert cfg["ckks_params"]["LogN"] == 13
    assert cfg["ckks_params"]["H"] == 2 * 8192 // 3  # uniform ternary mapped to its expected weight
    assert "boot_params" not in cfg
    boot = orion.orion_config(load_profile("P-boot-A").params, "lattigo")
    assert boot["boot_params"]["LogP"] == [61] * 8 and boot["ckks_params"]["H"] == 16384


def test_heir_scheme_param_parsing_and_parameter_file():
    heir = _module("heir")
    mlir = (
        "module attributes {ckks.schemeParam = #ckks.scheme_param<logN = 12, "
        "Q = [553648129, 70368744161281, 70368744177665], P = [1152921504606994433], "
        "logDefaultScale = 45, encryptionType = pk>} {}"
    )
    p = heir.parse_scheme_params(mlir)
    q = [553648129, 70368744161281, 70368744177665]
    assert p.log_n == 12 and p.log_q == [x.bit_length() for x in q] and p.log_scale == 45
    assert p.log_p == [(1152921504606994433).bit_length()]
    assert heir.parse_scheme_params("module {}") is None
    lowered = (
        "%param = lattigo.ckks.new_parameters_from_literal  <paramsLiteral = <logN = 14, "
        "Q = [36028797017456641, 35184370941953], P = [1152921504607338497], "
        "logDefaultScale = 45>> : () -> !param"
    )
    p2 = heir.parse_scheme_params(lowered)
    assert p2.log_n == 14 and p2.log_q == [55, 45] and p2.log_p == [61] and p2.log_scale == 45
    pf = heir.parameter_file(load_profile("P-small").params)
    assert pf["logN"] == 13 and len(pf["Q"]) == 5 and len(pf["P"]) == 1
    assert heir.go_name("tiny_mlp") == "Tiny_mlp"


def test_ant_ace_context_params_parsing():
    ace = _module("ant_ace")
    code = """CKKS_PARAMS* Get_context_params() {
  static CKKS_PARAMS parm = {
    LIB_ANT, 65536, 0, 2, 3, 60, 56, 2, 192, 4,
    { -1, 0, 1, 32 }
  };
  return &parm;
}"""
    p = ace.parse_context_params(code)
    assert p["N"] == 65536 and p["log_n"] == 16 and p["first_mod_bits"] == 60
    assert p["scale_bits"] == 56 and p["h"] == 192 and p["rot_idxs"] == [-1, 0, 1, 32]
    assert p["min_log_q"] == 60 + 2 * 56
    assert (
        ace.ckks_options(load_profile("P-boot-A"))
        == "-CKKS:poly_deg=65536:q0=55:sf=40:hw=16384:sbm"
    )
    assert ace.ckks_options(None) == "-CKKS:sbm"


def test_fhelipe_param_flags():
    fh = _module("fhelipe")
    flags = fh.param_flags(load_profile("P-small"))
    assert flags[:2] == ["--log_chunk_size", "12"]
    assert fh.param_flags(None) == []
    assert fh.reported_params(None)["N"] == 65536
