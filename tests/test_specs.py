import numpy as np
import pytest

from fhe_dnn_bench.reference import forward, reference_outputs, reference_sha256
from fhe_dnn_bench.spec import Category, find_spec, iter_specs
from fhe_dnn_bench.weights import content_sha256, generate_weights, splitmix64, uniform


def test_all_specs_validate_and_ids_unique():
    specs = iter_specs()
    ids = [s.id for s in specs]
    assert len(ids) == len(set(ids))
    assert {s.category for s in specs} == set(Category)


@pytest.mark.parametrize("bench_id", ["tiny_mlp", "dot_product"])
def test_smoke_hashes_are_reproducible(bench_id):
    spec = find_spec(bench_id)
    assert content_sha256(generate_weights(spec)) == spec.weights_sha256
    assert reference_sha256(spec) == spec.reference_outputs_sha256


def test_splitmix_is_stable():
    # Reference values of SplitMix64 seeded with 0 (Vigna's reference implementation).
    assert splitmix64(0, 2) == [0xE220A8397B1DCDAF, 0x6E789E6AA1B965F4]
    x = uniform(1, (1000,))
    assert x.min() >= -1 and x.max() < 1


def test_tiny_mlp_forward_matches_manual():
    spec = find_spec("tiny_mlp")
    w = generate_weights(spec)
    x = np.linspace(-1, 1, 16)
    h = w["fc1.weight"] @ x + w["fc1.bias"]
    expected = w["fc2.weight"] @ (h * h) + w["fc2.bias"]
    np.testing.assert_allclose(forward(spec, w, x), expected)
    inputs, outputs = reference_outputs(spec)
    assert inputs.shape == (4, 16) and outputs.shape == (4, 4)


def test_variant_points_are_one_factor_at_a_time():
    spec = find_spec("resnet20_cifar10")
    points = spec.variant_points()
    assert points[0] == spec.base_variant
    for p in points[1:]:
        assert sum(p[k] != spec.base_variant[k] for k in p) == 1


def test_table2_specs_carry_the_paper_figures():
    t2 = [s for s in iter_specs() if s.category is Category.ORION_TABLE2]
    assert len(t2) == 13
    for s in t2:
        assert s.torch_model and s.default_profile and s.published
        assert s.inputs_generator.kind == "dataset"
