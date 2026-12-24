"""Run the experiments. Parts are independent, so they can run at the same time.

    python run.py classic | cnn | gru | curve     # one part each
    python run.py report                          # tables and figures from results/
    python run.py all
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

from vsfc import classic, evaluate
from vsfc.data import LABELS, Split, load_all

OUT = Path(__file__).parent / "results"
SEEDS = (0, 1, 2)
CURVE_SIZES = (500, 1000, 2000, 4000, 8000, 11426)


def save(name, payload):
    OUT.mkdir(exist_ok=True)
    (OUT / f"{name}.json").write_text(json.dumps(payload, indent=1, ensure_ascii=False), encoding="utf-8")


def load(name):
    return json.loads((OUT / f"{name}.json").read_text(encoding="utf-8"))


def predict_ms(model, texts):
    start = time.perf_counter()
    model.predict(texts)
    return 1000 * (time.perf_counter() - start) / len(texts)


def run_classic():
    data, rows = load_all(), {}
    for name, options in classic.candidates().items():
        best = classic.select(options, data["train"], data["val"])
        pred = best["model"].predict(data["test"].texts)
        rows[name] = {"params": best["params"], "val_macro_f1": best["val_macro_f1"],
                      "fit_seconds": best["fit_seconds"], "predict_ms": predict_ms(best["model"], data["test"].texts),
                      **evaluate.metrics(data["test"].labels, pred), "predictions": pred.tolist()}
        print(f"{name:32s} val {rows[name]['val_macro_f1']:.3f}  test {rows[name]['macro_f1']:.3f} "
              f"acc {rows[name]['accuracy']:.3f}  {best['params']}", flush=True)
        if name == "Logistic regression, words":
            save("top_words", top_words(best["model"]))
    save("classic", rows)


def top_words(pipeline, k=12):
    vectoriser, model = pipeline[0], pipeline[-1]
    names = np.array(vectoriser.get_feature_names_out())
    return {LABELS[c]: names[np.argsort(-model.coef_[c])[:k]].tolist() for c in range(3)}


def run_deep(architecture, file_name):
    import torch
    from vsfc.deep import NeuralClassifier
    torch.set_num_threads(6)
    data, runs = load_all(), []
    for seed in SEEDS:
        model = NeuralClassifier(architecture, seed=seed).fit(data["train"], data["val"])
        pred = model.predict(data["test"].texts)
        runs.append({"seed": seed, "val_macro_f1": model.val_macro_f1_, "fit_seconds": model.fit_seconds_,
                     "predict_ms": predict_ms(model, data["test"].texts), "parameters": model.n_parameters,
                     "history": model.history_, **evaluate.metrics(data["test"].labels, pred),
                     "predictions": pred.tolist()})
        print(f"{architecture} seed {seed}: val {runs[-1]['val_macro_f1']:.3f} test {runs[-1]['macro_f1']:.3f} "
              f"acc {runs[-1]['accuracy']:.3f} {runs[-1]['fit_seconds']:.0f}s", flush=True)
    save(file_name, {"name": architecture, "runs": runs})


def run_curve():
    """Test macro-F1 as the training set grows; three random subsets per size."""
    import torch
    from vsfc.deep import NeuralClassifier
    torch.set_num_threads(6)
    data, rows = load_all(), []
    train = data["train"]
    for size in CURVE_SIZES:
        for seed in SEEDS:
            pick = np.random.default_rng(seed).permutation(len(train))[:size]
            part = Split([train.texts[i] for i in pick], [train.labels[i] for i in pick])
            options = classic.candidates()["Linear SVM, words+chars"]
            svm = classic.select(options, part, data["val"])["model"]
            cnn = NeuralClassifier("TextCNN", seed=seed).fit(part, data["val"])
            for name, model in (("Linear SVM", svm), ("TextCNN", cnn)):
                score = evaluate.metrics(data["test"].labels, model.predict(data["test"].texts))
                rows.append({"size": size, "seed": seed, "model": name, "macro_f1": score["macro_f1"]})
        print(size, [round(r["macro_f1"], 3) for r in rows if r["size"] == size], flush=True)
    save("curve", rows)


def run_report():
    from vsfc.report import build
    build(OUT, load, save, load_all()["test"])


PARTS = {"classic": run_classic, "cnn": lambda: run_deep("TextCNN", "cnn"),
         "gru": lambda: run_deep("BiGRU + attention", "gru"), "curve": run_curve, "report": run_report}

if __name__ == "__main__":
    wanted = sys.argv[1] if len(sys.argv) > 1 else "all"
    for part in (PARTS if wanted == "all" else [wanted]):
        PARTS[part]()
