"""Metrics and the two paired significance tests used in the report."""
from __future__ import annotations

import numpy as np
from scipy.stats import binomtest
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score


def metrics(y_true, y_pred) -> dict:
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, average="macro"),
        "weighted_f1": f1_score(y_true, y_pred, average="weighted"),
        "f1_per_class": f1_score(y_true, y_pred, average=None, labels=[0, 1, 2]).tolist(),
        "confusion": confusion_matrix(y_true, y_pred, labels=[0, 1, 2]).tolist(),
    }


def mcnemar(y_true, a, b) -> dict:
    """Exact McNemar test on the sentences where exactly one model is right."""
    y_true, a, b = map(np.asarray, (y_true, a, b))
    only_a = int(((a == y_true) & (b != y_true)).sum())
    only_b = int(((a != y_true) & (b == y_true)).sum())
    n = only_a + only_b
    return {"only_a": only_a, "only_b": only_b, "p": binomtest(only_a, n).pvalue if n else 1.0}


def bootstrap_macro_f1_difference(y_true, a, b, rounds=2000, seed=0) -> dict:
    """95% interval of macro-F1(a) - macro-F1(b), resampling test sentences in pairs."""
    y_true, a, b = map(np.asarray, (y_true, a, b))
    rng = np.random.default_rng(seed)

    def macro(truth, pred):
        table = np.bincount(truth * 3 + pred, minlength=9).reshape(3, 3)
        return np.mean(2 * table.diagonal() / np.maximum(table.sum(0) + table.sum(1), 1))

    diffs = []
    for _ in range(rounds):
        rows = rng.integers(0, len(y_true), len(y_true))
        diffs.append(macro(y_true[rows], a[rows]) - macro(y_true[rows], b[rows]))
    low, high = np.percentile(diffs, [2.5, 97.5])
    return {"difference": float(macro(y_true, a) - macro(y_true, b)), "low": float(low), "high": float(high)}
