from pathlib import Path

import pandas as pd
import pytest

from core.dataset import Dataset
from core.logistic_regression import LogisticRegressionModel
from pipeline.trainer import Trainer

DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "patient_data.csv"


@pytest.fixture(scope="session")
def raw_df():
    return pd.read_csv(DATA_PATH)


@pytest.fixture(scope="session")
def data():
    return Dataset(path=str(DATA_PATH))


@pytest.fixture(scope="session")
def trained_logreg(data):
    return Trainer(LogisticRegressionModel(), data).train()
