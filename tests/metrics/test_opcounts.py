from fhe_dnn_bench.metrics.opcounts import (
    CountingProxy,
    Op,
    OpCounts,
    count_ant_ace_c,
    count_eva_dot,
    count_fhelipe_df,
    count_hecate_mlir,
    count_lattigo_mlir,
    cross_check,
)


class FakeEvaluator:
    def rotate(self, ct, k):
        return ct

    def mul(self, a, b):
        return a

    def mul_scalar(self, a, s):
        return a

    attribute = 42


def test_counting_proxy_counts_and_forwards():
    counts = OpCounts()
    ev = CountingProxy(
        FakeEvaluator(),
        {
            "rotate": Op.ROTATE,
            "mul": (Op.CTCT_MUL, Op.RESCALE),
            "mul_scalar": lambda _a, s: Op.SCALAR_MUL if s != 1 else None,
        },
        counts,
    )
    ev.layer = "fc1"
    assert ev.rotate("ct", 1) == "ct"
    ev.mul("a", "b")
    ev.mul_scalar("a", 1)
    ev.mul_scalar("a", 2)
    assert ev.attribute == 42
    d = counts.as_dict()
    assert d["rot"] == 1 and d["ctct_mul"] == 1 and d["rescale"] == 1 and d["scalar_mul"] == 1
    assert counts.per_layer["fc1"]["rot"] == 1


def test_as_dict_keeps_driver_specific_keys():
    c = OpCounts()
    c.add("linear_transform", 2)
    assert c.as_dict()["linear_transform"] == 2
    assert c.as_dict()["bts"] == 0


def test_derived_key_switches():
    c = OpCounts()
    c.add(Op.ROTATE, 3)
    c.add(Op.RELINEARIZE, 2)
    assert c.derived_key_switches() == 5


def test_lattigo_mlir_parser():
    text = """
    %1 = lattigo.ckks.rotate_new %ev, %ct {offset = 1} : (!e, !lattigo.rlwe.ciphertext) -> !c
    %2 = lattigo.ckks.mul_new %ev, %ct, %pt : (!e, !ct, !lattigo.rlwe.plaintext) -> !c
    %3 = lattigo.ckks.mul_new %ev, %ct, %ct : (!e, !ct, !lattigo.rlwe.ciphertext) -> !c
    %4 = lattigo.ckks.relinearize_new %ev, %3 : (!e, !c) -> !c
    %5 = lattigo.ckks.rescale_new %ev, %4 : (!e, !c) -> !c
    %6 = lattigo.ckks.bootstrap %bev, %5 : (!b, !c) -> !c
    """
    d = count_lattigo_mlir(text).as_dict()
    assert d == {**d, "rot": 1, "ptct_mul": 1, "ctct_mul": 1, "relin": 1, "rescale": 1, "bts": 1}


def test_lattigo_mlir_parser_with_type_aliases():
    # Lines as emitted by heir-opt (heir_py 2026.12.1) for tiny_mlp.
    text = """
    %ct_6 = lattigo.ckks.mul %evaluator, %ct_4, %pt_5, %ct_0 : (!evaluator, !ct, !pt, !ct) -> !ct
    %ct_8 = lattigo.ckks.mul %evaluator, %ct_7, %ct_7, %ct_0 : (!evaluator, !ct, !ct, !ct) -> !ct
    """
    d = count_lattigo_mlir(text).as_dict()
    assert (d["ptct_mul"], d["ctct_mul"]) == (1, 1)


def test_fhelipe_df_parser():
    text = (
        "0 InputC\n1 RotateC 1\n2 MulCC 0 1\n3 RescaleC 2\n4 BootstrapC 3\n5 MulCP 4\n6 AddCC 4 5\n"
    )
    d = count_fhelipe_df(text).as_dict()
    assert (
        d["rot"],
        d["ctct_mul"],
        d["relin"],
        d["rescale"],
        d["bts"],
        d["ptct_mul"],
        d["add"],
    ) == (
        1,
        1,
        1,
        1,
        1,
        1,
        1,
    )


def test_ant_ace_parser_skips_definitions():
    text = """
CIPHERTEXT Rotate(CIPHERTEXT ciph_0, int32_t rot_idx_1) {
  return x;
}
bool Main_graph() {
  a = Rotate(b, 1);
  c = Rescale(a);
  for (int i = 0; i < 4; ++i) { d = Rotate(c, i); }
  Bootstrap(d, 0);
}
"""
    d = count_ant_ace_c(text).as_dict()
    assert (d["rot"], d["rescale"], d["bts"]) == (2, 1, 1)


def test_cross_check():
    a, b = OpCounts(), OpCounts()
    a.add(Op.ROTATE, 10)
    b.add(Op.ROTATE, 10)
    assert cross_check(a, b).agree
    b.add(Op.BOOTSTRAP, 1)
    cc = cross_check(a, b)
    assert not cc.agree and cc.mismatches == {"bts": (0, 1)}


def test_eva_dot_parser():
    # Node and edge lines as emitted by EVA's Program.to_DOT() (attribute boxes omitted).
    text = """digraph "t" {
t0 [label="Input : Cipher"];
t2 [label="Constant"];
t3 [label="Encode"];
t4 [label="Mul"];
t5 [label="RotateLeftConst(1)"];
t6 [label="Mul"];
t7 [label="Relinearize"];
t8 [label="Rescale(60)"];
t9 [label="Add"];
t2 -> t3 [label="0"];
t3 -> t4 [label="0"];
t0 -> t4 [label="1"];
t4 -> t5 [label="0"];
t5 -> t6 [label="0"];
t4 -> t6 [label="1"];
t6 -> t7 [label="0"];
t7 -> t8 [label="0"];
t8 -> t9 [label="0"];
}"""
    d = count_eva_dot(text).as_dict()
    assert (d["ptct_mul"], d["ctct_mul"], d["rot"], d["relin"], d["rescale"], d["add"]) == (
        1,
        1,
        1,
        1,
        1,
        1,
    )


def test_hecate_mlir_parser():
    # Generic-form CKKS-dialect ops as written by hecate-opt (types abbreviated).
    text = """
    %0 = "ckks.modswitchc"(%arg0, %arg0) <{downFactor = 10 : i64}> : (t, t) -> t
    %2 = "ckks.encode"(%1) <{level = 3 : i64, scale = 40 : i64, value = 0 : i64}> : (p) -> p
    %4 = "ckks.mulcp"(%3, %0, %2) : (t, t, p) -> t
    %6 = "ckks.rotatec"(%5, %0) <{offset = array<i64: 1>}> : (t, t) -> t
    %7 = "ckks.addcc"(%6, %6, %4) : (t, t, t) -> t
    %8 = "ckks.mulcc"(%7, %7, %7) : (t, t, t) -> t
    %9 = "ckks.rescalec"(%8, %8) : (t, t) -> t
    %10 = "ckks.bootstrapc"(%9, %9) <{targetLevel = 13 : i64}> : (t, t) -> t
    """
    d = count_hecate_mlir(text).as_dict()
    assert (d["mod_drop"], d["ptct_mul"], d["rot"], d["add"], d["ctct_mul"]) == (1, 1, 1, 1, 1)
    assert (d["relin"], d["rescale"], d["bts"]) == (1, 1, 1)
