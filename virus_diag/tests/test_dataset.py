import numpy as np


def test_split_sizes(data):
    assert data.X_train.shape[1] == 30
    assert data.X_test.shape[1] == 30
    assert len(data.X_train) + len(data.X_test) == 569
    assert len(data.X_test) == int(569 * 0.2)


def test_labels_are_binary(data):
    assert set(np.unique(data.y_train)) <= {0, 1}
    assert set(np.unique(data.y_test)) <= {0, 1}


def test_train_is_standardised(data):
    assert np.allclose(data.X_train.mean(axis=0), 0, atol=1e-6)
