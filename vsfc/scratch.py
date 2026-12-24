"""Multinomial Naive Bayes and softmax regression written from the formulas.

Both accept SciPy sparse matrices and follow the scikit-learn fit/predict shape,
so the tests can compare them with the library versions. The scikit-learn base
classes only make them usable inside a Pipeline.
"""
from __future__ import annotations

import numpy as np
from scipy import sparse
from sklearn.base import BaseEstimator, ClassifierMixin


def _one_hot(y: np.ndarray, n_classes: int) -> np.ndarray:
    out = np.zeros((len(y), n_classes))
    out[np.arange(len(y)), y] = 1.0
    return out


class NaiveBayes(ClassifierMixin, BaseEstimator):
    """P(c | d) is proportional to P(c) * product over words of P(w | c)^count(w, d)."""

    def __init__(self, alpha: float = 1.0, uniform_prior: bool = False):
        self.alpha = alpha
        self.uniform_prior = uniform_prior

    def fit(self, X: sparse.csr_matrix, y) -> "NaiveBayes":
        y = np.asarray(y)
        n_classes = int(y.max()) + 1
        targets = _one_hot(y, n_classes)
        counts = (X.T @ targets).T + self.alpha          # class x word, Laplace smoothing
        self.log_likelihood_ = np.log(counts) - np.log(counts.sum(axis=1, keepdims=True))
        prior = np.full(n_classes, 1 / n_classes) if self.uniform_prior else targets.mean(axis=0)
        self.log_prior_ = np.log(prior)
        return self

    def joint_log_likelihood(self, X) -> np.ndarray:
        return X @ self.log_likelihood_.T + self.log_prior_

    def predict(self, X) -> np.ndarray:
        return self.joint_log_likelihood(X).argmax(axis=1)


class SoftmaxRegression(ClassifierMixin, BaseEstimator):
    """Multinomial logistic regression with L2, trained by mini-batch Adam.

    Loss = mean over samples of  w_y * (-log softmax(xW + b)_y)  +  l2/2 * ||W||^2
    """

    def __init__(self, l2=1e-5, lr=0.02, epochs=20, batch_size=128, balanced=True, seed=0):
        self.l2, self.lr, self.epochs = l2, lr, epochs
        self.batch_size, self.balanced, self.seed = batch_size, balanced, seed

    @staticmethod
    def _log_softmax(z: np.ndarray) -> np.ndarray:
        z = z - z.max(axis=1, keepdims=True)
        return z - np.log(np.exp(z).sum(axis=1, keepdims=True))

    def loss_and_grad(self, X, targets, weights, W, b):
        log_p = self._log_softmax(X @ W + b)
        n = X.shape[0]
        loss = -(weights * (log_p * targets).sum(axis=1)).sum() / n
        loss += 0.5 * self.l2 * (W ** 2).sum()
        error = (np.exp(log_p) - targets) * weights[:, None] / n
        return loss, np.asarray(X.T @ error) + self.l2 * W, error.sum(axis=0)

    def fit(self, X: sparse.csr_matrix, y) -> "SoftmaxRegression":
        X, y = sparse.csr_matrix(X), np.asarray(y)
        rng = np.random.default_rng(self.seed)
        n, d = X.shape
        k = int(y.max()) + 1
        targets = _one_hot(y, k)
        class_weight = n / (k * targets.sum(axis=0)) if self.balanced else np.ones(k)
        weights = class_weight[y]
        params = [np.zeros((d, k)), np.zeros(k)]
        m = [np.zeros_like(p) for p in params]
        v = [np.zeros_like(p) for p in params]
        step = 0
        self.history_ = []
        for _ in range(self.epochs):
            order, total = rng.permutation(n), 0.0
            for start in range(0, n, self.batch_size):
                rows = order[start:start + self.batch_size]
                loss, *grads = self.loss_and_grad(X[rows], targets[rows], weights[rows], *params)
                total += loss * len(rows)
                step += 1
                for i, g in enumerate(grads):
                    m[i] = 0.9 * m[i] + 0.1 * g
                    v[i] = 0.999 * v[i] + 0.001 * g * g
                    m_hat, v_hat = m[i] / (1 - 0.9 ** step), v[i] / (1 - 0.999 ** step)
                    params[i] = params[i] - self.lr * m_hat / (np.sqrt(v_hat) + 1e-8)
            self.history_.append(total / n)
        self.W_, self.b_ = params
        return self

    def predict_proba(self, X) -> np.ndarray:
        return np.exp(self._log_softmax(X @ self.W_ + self.b_))

    def predict(self, X) -> np.ndarray:
        return self.predict_proba(X).argmax(axis=1)
