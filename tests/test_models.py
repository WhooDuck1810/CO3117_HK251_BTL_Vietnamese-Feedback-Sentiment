import numpy as np
import pytest
from scipy import sparse
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB

from vsfc.data import normalise
from vsfc.evaluate import bootstrap_macro_f1_difference, mcnemar
from vsfc.scratch import NaiveBayes, SoftmaxRegression


@pytest.fixture
def toy():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 3, 400)
    rates = np.full((3, 30), 0.3)
    for c in range(3):
        rates[c, c * 10:c * 10 + 10] = 1.0
    return sparse.csr_matrix(rng.poisson(rates[y])), y


def test_naive_bayes_equals_sklearn(toy):
    X, y = toy
    ours, theirs = NaiveBayes(0.5).fit(X, y), MultinomialNB(alpha=0.5).fit(X, y)
    np.testing.assert_allclose(ours.log_likelihood_, theirs.feature_log_prob_)
    np.testing.assert_allclose(ours.joint_log_likelihood(X), theirs._joint_log_likelihood(X))


def test_softmax_gradient_matches_finite_differences(toy):
    X, y = toy
    X, model = X[:20], SoftmaxRegression(l2=0.1)
    targets, weights = np.eye(3)[y[:20]], np.linspace(0.5, 2, 20)
    rng = np.random.default_rng(1)
    W, b = rng.normal(size=(30, 3)), rng.normal(size=3)
    _, grad_w, grad_b = model.loss_and_grad(X, targets, weights, W, b)
    eps = 1e-6
    for i, j in [(0, 0), (12, 1), (29, 2)]:
        step = np.zeros_like(W)
        step[i, j] = eps
        up = model.loss_and_grad(X, targets, weights, W + step, b)[0]
        down = model.loss_and_grad(X, targets, weights, W - step, b)[0]
        assert grad_w[i, j] == pytest.approx((up - down) / (2 * eps), abs=1e-6)
    up = model.loss_and_grad(X, targets, weights, W, b + np.array([eps, 0, 0]))[0]
    down = model.loss_and_grad(X, targets, weights, W, b - np.array([eps, 0, 0]))[0]
    assert grad_b[0] == pytest.approx((up - down) / (2 * eps), abs=1e-6)


def test_softmax_agrees_with_sklearn(toy):
    X, y = toy
    n = X.shape[0]
    # Full batches: the comparison is about the optimum, not about mini-batch noise.
    ours = SoftmaxRegression(l2=1 / n, epochs=3000, batch_size=n, balanced=False, lr=0.01).fit(X, y)
    theirs = LogisticRegression(C=1.0, max_iter=2000).fit(X, y)
    assert np.abs(ours.predict_proba(X) - theirs.predict_proba(X)).max() < 0.005


def test_mcnemar_and_bootstrap():
    y = np.array([0, 1, 2] * 50)
    wrong = y.copy()
    wrong[:20] = (y[:20] + 1) % 3
    result = mcnemar(y, y, wrong)
    assert (result["only_a"], result["only_b"]) == (20, 0) and result["p"] < 1e-4
    interval = bootstrap_macro_f1_difference(y, y, wrong, rounds=200)
    assert interval["low"] > 0
    assert bootstrap_macro_f1_difference(y, y, y, rounds=50)["difference"] == 0


def test_normalise_hides_names():
    assert normalise("Thầy  wzjwz208 dạy hay .") == "thầy person dạy hay ."


def test_neural_models_ignore_padding():
    import torch
    from vsfc.deep import ARCHITECTURES
    torch.manual_seed(0)
    x = torch.randint(2, 50, (4, 12))
    padded = torch.cat([x, torch.zeros(4, 20, dtype=torch.long)], dim=1)
    net = ARCHITECTURES["BiGRU + attention"](50).eval()
    torch.testing.assert_close(net(x), net(padded), atol=1e-5, rtol=1e-4)
