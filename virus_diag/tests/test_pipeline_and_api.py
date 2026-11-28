import pickle

import pytest

from app.api import DiagnosticAPI
from clinical_predictor import ClinicalPredictor
from pipeline.evaluator import Evaluator
from pipeline.trainer import Trainer


class FakeModel:
    def __init__(self, value):
        self.value = value

    def predict(self, X):
        return [self.value]


def test_evaluator_returns_all_metrics(trained_logreg, data):
    scores = Evaluator().evaluate(trained_logreg, data.X_test, data.y_test)
    assert set(scores) == {"accuracy", "precision", "recall", "f1"}
    assert all(0 <= v <= 1 for v in scores.values())


def test_trainer_save_roundtrip(trained_logreg, data, tmp_path):
    path = tmp_path / "model.pkl"
    Trainer(trained_logreg, data).save(str(path))
    with open(path, "rb") as f:
        saved = pickle.load(f)
    assert set(saved) == {"model", "scaler"}


def test_predictor_rejects_object_without_predict():
    with pytest.raises(TypeError):
        ClinicalPredictor(object())


@pytest.mark.parametrize("value, expected", [(0.9, "Infecté"), (0.1, "Sain"), (0.5, "Infecté")])
def test_predictor_threshold(value, expected):
    assert ClinicalPredictor(FakeModel(value)).diagnose(None) == expected


def test_api_end_to_end(trained_logreg, data, raw_df, tmp_path):
    path = tmp_path / "model.pkl"
    Trainer(trained_logreg, data).save(str(path))
    api = DiagnosticAPI(str(path))

    features = raw_df.drop(columns="target").iloc[0].tolist()
    # le patient 0 est un cas malin (target = 1)
    assert raw_df["target"].iloc[0] == 1
    assert api.diagnose(features) == "Infecté"
