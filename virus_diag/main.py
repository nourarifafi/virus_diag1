from core.dataset import Dataset
from core.logistic_regression import LogisticRegressionModel
from core.neural_network import NeuralNetworkModel
from pipeline.evaluator import Evaluator
from pipeline.trainer import Trainer

data = Dataset()

for nom, modele in [
    ("Régression logistique", LogisticRegressionModel()),
    ("Réseau de neurones", NeuralNetworkModel()),
]:
    trainer = Trainer(modele, data)
    trainer.train()
    print(nom, Evaluator().evaluate(modele, data.X_test, data.y_test))

trainer.save("model.pkl")   # sauvegarde le dernier modèle entraîné
print("Modèle sauvegardé dans model.pkl")
