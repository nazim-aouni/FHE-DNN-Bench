import math

import numpy as np
import pytest

from fhe_dnn_bench.metrics.precision import (
    PRECISION_CAP_BITS,
    PrecisionReport,
    accuracy_delta_pp,
    argmax_agreement,
    precision_bits,
    rel_precision_bits,
)


def test_precision_bits():
    plain = np.array([1.0, 2.0])
    assert precision_bits(plain + 2**-12, plain) == pytest.approx(12.0)
    assert precision_bits(plain, plain) == PRECISION_CAP_BITS


def test_precision_rejects_shape_mismatch():
    with pytest.raises(ValueError):
        precision_bits(np.zeros(3), np.zeros(4))


def test_argmax_and_accuracy_delta():
    plain = np.array([[0.1, 0.9], [0.8, 0.2]])
    fhe = np.array([[0.2, 0.7], [0.3, 0.6]])
    labels = np.array([1, 0])
    assert argmax_agreement(fhe, plain) == 0.5
    assert accuracy_delta_pp(fhe, plain, labels) == -50.0


def test_report_skips_argmax_for_scalars():
    rep = PrecisionReport.compute(np.array([[1.0]]), np.array([[1.0 + 2**-20]]))
    assert rep.argmax_agreement is None
    assert math.isclose(rep.precision_bits, 20.0, rel_tol=1e-6)


def test_relative_precision_scales_with_the_output():
    y = np.array([[0.04, -0.02]])
    assert rel_precision_bits(y + 2**-10, y) == pytest.approx(-np.log2(2**-10 / 0.04))
    assert rel_precision_bits(y, y) == PRECISION_CAP_BITS
    assert rel_precision_bits(np.ones((1, 2)), np.zeros((1, 2))) == 0.0
