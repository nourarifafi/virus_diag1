import pickle

import numpy as np

from clinical_predictor import ClinicalPredictor


class DiagnosticAPI:
    """Charge le modèle sauvegardé et expose une méthode de diagnostic."""

    def __init__(self, path="model.pkl"):
        with open(path, "rb") as f:
            saved = pickle.load(f)
        self.scaler = saved["scaler"]
        self.predictor = ClinicalPredictor(saved["model"])

    def diagnose(self, features):
        """features : liste de 30 valeurs (les caractéristiques du patient)."""
        X = self.scaler.transform(np.array([features]))
        return self.predictor.diagnose(X)
