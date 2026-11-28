import numpy as np
import pytest

from core.logistic_regression import LogisticRegressionModel
from core.model import Model
from core.neural_network import NeuralNetworkModel
from core.optimizer import GradientDescent
from pipeline.evaluator import Evaluator
from pipeline.trainer import Trainer


def test_gradient_descent_update():
    assert GradientDescent(0.5).update(2.0, 4.0) == 0.0


def test_model_is_abstract():
    with pytest.raises(TypeError):
        Model()


@pytest.mark.parametrize("model_cls", [LogisticRegressionModel, NeuralNetworkModel])
def test_model_learns(model_cls, data):
    model = Trainer(model_cls(), data).train()
    proba = model.predict(data.X_test)
    assert proba.shape == (len(data.X_test),)
    assert ((proba >= 0) & (proba <= 1)).all()
    scores = Evaluator().evaluate(model, data.X_test, data.y_test)
    assert scores["accuracy"] >= 0.90
    assert scores["recall"] >= 0.85


def test_training_is_deterministic(data):
    a = Trainer(NeuralNetworkModel(), data).train().predict(data.X_test)
    b = Trainer(NeuralNetworkModel(), data).train().predict(data.X_test)
    assert np.allclose(a, b)
