"""Classic models. Every candidate is chosen on the validation split only."""
from __future__ import annotations

import time

from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.pipeline import FeatureUnion, make_pipeline
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier

from .scratch import NaiveBayes, SoftmaxRegression

# Words are separated by spaces, so split on whitespace and keep punctuation and emoticon tokens.
TOKEN = r"\S+"


def word_counts():
    return CountVectorizer(token_pattern=TOKEN, ngram_range=(1, 2), min_df=2)


def word_tfidf():
    return TfidfVectorizer(token_pattern=TOKEN, ngram_range=(1, 2), min_df=2, sublinear_tf=True)


def word_char_tfidf():
    return FeatureUnion([
        ("word", word_tfidf()),
        ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=3, sublinear_tf=True)),
    ])


def candidates() -> dict[str, list[tuple[dict, object]]]:
    """Model name -> list of (hyper-parameters, unfitted pipeline)."""
    grid: dict[str, list] = {"Majority class": [({}, make_pipeline(word_counts(), DummyClassifier()))]}
    grid["Naive Bayes (scratch)"] = [
        ({"alpha": a, "uniform_prior": u}, make_pipeline(word_counts(), NaiveBayes(a, u)))
        for a in (0.1, 0.3, 1.0) for u in (False, True)]
    grid["Decision tree"] = [
        ({"min_samples_leaf": m}, make_pipeline(word_tfidf(), DecisionTreeClassifier(
            min_samples_leaf=m, class_weight="balanced", random_state=0))) for m in (2, 5, 20)]
    grid["Random forest"] = [
        ({"min_samples_leaf": m}, make_pipeline(word_tfidf(), RandomForestClassifier(
            300, min_samples_leaf=m, class_weight="balanced_subsample", n_jobs=6, random_state=0)))
        for m in (1, 2, 4)]
    grid["Softmax regression (scratch)"] = [
        ({"l2": l2}, make_pipeline(word_tfidf(), SoftmaxRegression(l2=l2))) for l2 in (1e-5, 1e-4, 1e-3)]
    for name, vec in (("words", word_tfidf), ("words+chars", word_char_tfidf)):
        grid[f"Logistic regression, {name}"] = [
            ({"C": c}, make_pipeline(vec(), LogisticRegression(C=c, class_weight="balanced", max_iter=2000)))
            for c in (1, 4, 16)]
        grid[f"Linear SVM, {name}"] = [
            ({"C": c}, make_pipeline(vec(), LinearSVC(C=c, class_weight="balanced")))
            for c in (0.05, 0.2, 1.0)]
    return grid


def select(options, train, val):
    """Fit every option on train, keep the one with the best validation macro-F1."""
    best = None
    for params, model in options:
        start = time.perf_counter()
        model.fit(train.texts, train.labels)
        seconds = time.perf_counter() - start
        score = f1_score(val.labels, model.predict(val.texts), average="macro")
        if best is None or score > best["val_macro_f1"]:
            best = {"params": params, "model": model, "val_macro_f1": score, "fit_seconds": seconds}
    return best
