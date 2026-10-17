import pickle


class Trainer:
    """Responsable UNIQUEMENT de l'entraînement et de la sauvegarde."""

    def __init__(self, model, dataset):
        self.model = model
        self.dataset = dataset

    def train(self):
        self.model.fit(self.dataset.X_train, self.dataset.y_train)
        return self.model

    def save(self, path="model.pkl"):
        with open(path, "wb") as f:
            pickle.dump({"model": self.model, "scaler": self.dataset.scaler}, f)
