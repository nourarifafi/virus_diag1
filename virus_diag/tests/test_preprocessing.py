import numpy as np

from utils.preprocessing import StandardScaler


def test_scaler_centers_and_reduces():
    rng = np.random.default_rng(0)
    X = rng.normal(5, 3, (200, 4))
    Z = StandardScaler().fit(X).transform(X)
    assert np.allclose(Z.mean(axis=0), 0, atol=1e-6)
    assert np.allclose(Z.std(axis=0), 1, atol=1e-6)


def test_scaler_constant_column_is_finite():
    X = np.ones((10, 2))
    Z = StandardScaler().fit(X).transform(X)
    assert np.isfinite(Z).all()
