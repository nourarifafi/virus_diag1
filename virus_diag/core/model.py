from abc import ABC, abstractmethod


class Model(ABC):
    """Classe abstraite : tout modèle doit avoir fit() et predict()."""

    @abstractmethod
    def fit(self, X, y):
        """Entraîne le modèle."""

    @abstractmethod
    def predict(self, X):
        """Retourne une probabilité entre 0 et 1 pour chaque patient."""
