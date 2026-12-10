"""Shared model graphs: shape inference, exact transforms and the vector lowering."""

import numpy as np
import pytest

from fhe_dnn_bench.models import activations as acts
from fhe_dnn_bench.models import build_graph, model_params, model_reference, transforms
from fhe_dnn_bench.models import vector as vec
from fhe_dnn_bench.models.reference import forward
from fhe_dnn_bench.spec import find_spec, iter_specs

ARCH_SPECS = [s.id for s in iter_specs() if s.architecture is not None]
SMALL = ["lenet5_mnist", "mlp_mnist", "lola_mnist", "conv2d", "matvec_pt_ct", "activation_poly"]


@pytest.mark.parametrize("bench_id", ARCH_SPECS)
def test_every_graph_builds_with_the_declared_shapes(bench_id):
    spec = find_spec(bench_id)
    graph = build_graph(spec)
    assert tuple(graph.input_shape) == tuple(spec.input_shape)
    if spec.output_shape is not None:  # shape-parameterized kernels leave it to the variant
        assert int(np.prod(graph.output_shape)) == int(np.prod(spec.output_shape))


def test_sign_composite_relu_is_close_to_relu():
    x = np.linspace(-1, 1, 201)
    y = acts.activation("relu", x, acts.NumpyOps(), bound=1.0)
    assert np.max(np.abs(y - np.maximum(x, 0))[np.abs(x) > 0.05]) < 0.02


@pytest.mark.parametrize("bench_id", ["lenet5_mnist", "mlp_mnist"])
def test_batchnorm_folding_and_pool_conversion_are_exact(bench_id, tmp_path):
    spec = find_spec(bench_id)
    graph, params = build_graph(spec), model_params(spec, cache=tmp_path)
    x, y = model_reference(spec, cache=tmp_path)
    g2, p2 = transforms.fold_batchnorm(graph, params)
    g2, p2 = transforms.pools_to_convs(g2, p2)
    assert "batchnorm" not in g2.ops()
    out = forward(g2, p2, x)
    np.testing.assert_allclose(out.reshape(y.shape), y, atol=1e-9)


@pytest.mark.parametrize("bench_id", SMALL)
def test_vector_lowering_matches_the_reference(bench_id, tmp_path):
    spec = find_spec(bench_id)
    graph = build_graph(spec)
    n = vec.slots_needed(graph)
    g2, p2 = vec.prepare(graph, model_params(spec, cache=tmp_path))
    x, y = model_reference(spec, cache=tmp_path)
    v = np.zeros(n)
    v[: x[0].size] = x[0].reshape(-1)
    out, _depth = vec.VectorProgram(g2, p2, n, vec.NumpyVectorOps()).run((v, 0))
    np.testing.assert_allclose(out[: y[0].size], y[0].reshape(-1), atol=1e-8)


def test_cache_is_built_in_a_child_process(tmp_path):
    from fhe_dnn_bench.models import ensure_cached

    spec = find_spec("mlp_mnist")
    ensure_cached(spec, tmp_path)
    assert len(list(tmp_path.glob("mlp_mnist-*.npz"))) == 1
    x, y = model_reference(spec, cache=tmp_path)
    assert x.shape[0] == y.shape[0]
