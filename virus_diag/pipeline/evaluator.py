from utils import metrics


class Evaluator:
    """Mesure les performances d'un modèle sur le jeu de test."""

    def evaluate(self, model, X_test, y_test, seuil=0.5):
        pred = (model.predict(X_test) >= seuil).astype(int)
        return {
            "accuracy": round(metrics.accuracy(y_test, pred), 4),
            "precision": round(metrics.precision(y_test, pred), 4),
            "recall": round(metrics.recall(y_test, pred), 4),
            "f1": round(metrics.f1(y_test, pred), 4),
        }
