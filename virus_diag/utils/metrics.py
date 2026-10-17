import numpy as np


def accuracy(y, p):
    return float(np.mean(y == p))


def precision(y, p):
    tp = np.sum((y == 1) & (p == 1))
    return float(tp / max(np.sum(p == 1), 1))


def recall(y, p):
    tp = np.sum((y == 1) & (p == 1))
    return float(tp / max(np.sum(y == 1), 1))


def f1(y, p):
    pr, rc = precision(y, p), recall(y, p)
    return float(2 * pr * rc / (pr + rc + 1e-8))
