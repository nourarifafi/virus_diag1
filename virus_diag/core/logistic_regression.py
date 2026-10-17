import numpy as np

from core.model import Model
from core.optimizer import GradientDescent


class LogisticRegressionModel(Model):
    def __init__(self, optimizer=None, epochs=500):
        self.opt = optimizer or GradientDescent(0.1)
        self.epochs = epochs

    @staticmethod
    def _sigmoid(z):
        return 1 / (1 + np.exp(-z))

    def fit(self, X, y):
        self.w = np.zeros(X.shape[1])
        self.b = 0.0
        for _ in range(self.epochs):
            p = self._sigmoid(X @ self.w + self.b)
            self.w = self.opt.update(self.w, X.T @ (p - y) / len(y))
            self.b = self.opt.update(self.b, np.mean(p - y))
        return self

    def predict(self, X):
        return self._sigmoid(np.asarray(X) @ self.w + self.b)
