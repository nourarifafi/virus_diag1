import numpy as np
import pytest

from utils import metrics

Y = np.array([1, 1, 0, 0, 1, 0])
P = np.array([1, 0, 0, 1, 1, 0])  # tp=2, fp=1, fn=1, tn=2


def test_accuracy():
    assert metrics.accuracy(Y, P) == pytest.approx(4 / 6)


def test_precision():
    assert metrics.precision(Y, P) == pytest.approx(2 / 3)


def test_recall():
    assert metrics.recall(Y, P) == pytest.approx(2 / 3)


def test_f1():
    assert metrics.f1(Y, P) == pytest.approx(2 / 3, abs=1e-6)


def test_no_positive_prediction_does_not_divide_by_zero():
    p = np.zeros_like(Y)
    assert metrics.precision(Y, p) == 0.0
    assert metrics.f1(Y, p) == 0.0
