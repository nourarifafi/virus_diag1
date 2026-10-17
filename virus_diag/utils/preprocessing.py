import numpy as np


class StandardScaler:
    """Normalise les caractéristiques : (x - moyenne) / écart-type."""

    def fit(self, X):
        X = np.asarray(X, dtype=float)
        self.mean = X.mean(axis=0)
        self.std = X.std(axis=0) + 1e-8
        return self

    def transform(self, X):
        return (np.asarray(X, dtype=float) - self.mean) / self.std
