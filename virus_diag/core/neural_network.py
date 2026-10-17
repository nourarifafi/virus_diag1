import numpy as np

from core.model import Model
from core.optimizer import GradientDescent


class NeuralNetworkModel(Model):
    """Réseau de neurones : 30 entrées -> 16 neurones (tanh) -> 1 sortie (sigmoïde)."""

    def __init__(self, hidden=16, optimizer=None, epochs=500, seed=0):
        self.h = hidden
        self.epochs = epochs
        self.opt = optimizer or GradientDescent(0.1)
        self.rng = np.random.default_rng(seed)

    @staticmethod
    def _sig(z):
        return 1 / (1 + np.exp(-z))

    def fit(self, X, y):
        self.W1 = self.rng.normal(0, 0.1, (X.shape[1], self.h))
        self.b1 = np.zeros(self.h)
        self.W2 = self.rng.normal(0, 0.1, self.h)
        self.b2 = 0.0
        for _ in range(self.epochs):
            A = np.tanh(X @ self.W1 + self.b1)          # couche cachée
            p = self._sig(A @ self.W2 + self.b2)        # sortie
            d2 = (p - y) / len(y)
            d1 = np.outer(d2, self.W2) * (1 - A ** 2)   # rétropropagation
            self.W2 = self.opt.update(self.W2, A.T @ d2)
            self.b2 = self.opt.update(self.b2, d2.sum())
            self.W1 = self.opt.update(self.W1, X.T @ d1)
            self.b1 = self.opt.update(self.b1, d1.sum(axis=0))
        return self

    def predict(self, X):
        A = np.tanh(np.asarray(X) @ self.W1 + self.b1)
        return self._sig(A @ self.W2 + self.b2)
