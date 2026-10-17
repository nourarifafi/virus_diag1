import numpy as np
import pandas as pd

from utils.preprocessing import StandardScaler


class Dataset:
    """Charge le CSV, sépare train/test et normalise les données."""

    def __init__(self, path="data/patient_data.csv", test_size=0.2, seed=42):
        df = pd.read_csv(path)
        X = df.drop(columns="target").values
        y = df["target"].values

        idx = np.random.default_rng(seed).permutation(len(X))
        n_test = int(len(X) * test_size)
        test, train = idx[:n_test], idx[n_test:]

        self.scaler = StandardScaler().fit(X[train])
        self.X_train = self.scaler.transform(X[train])
        self.y_train = y[train]
        self.X_test = self.scaler.transform(X[test])
        self.y_test = y[test]
