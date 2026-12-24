"""Turn results/*.json into the figures, tables and tests quoted in docs/REPORT.md."""
from __future__ import annotations

from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

from .data import LABELS  # noqa: E402
from .evaluate import bootstrap_macro_f1_difference, mcnemar  # noqa: E402

FIGURES = Path(__file__).resolve().parent.parent / "docs" / "figures"
BLUE, ORANGE, AQUA, INK, MUTED, GRID = "#257de0", "#f47230", "#00b894", "#191919", "#666666", "#e4e4e4"
BLUES = LinearSegmentedColormap.from_list("blues", ["#ffffff", "#cce3fd", "#6aabf1", "#1b64be"])

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "text.color": INK, "axes.labelcolor": MUTED,
    "axes.edgecolor": GRID, "xtick.color": MUTED, "ytick.color": INK, "axes.spines.top": False,
    "axes.spines.right": False, "axes.titlelocation": "left", "axes.titlesize": 11, "savefig.dpi": 160,
    "savefig.bbox": "tight", "figure.facecolor": "white",
})


def _save(figure, name):
    FIGURES.mkdir(parents=True, exist_ok=True)
    figure.savefig(FIGURES / f"{name}.png")
    plt.close(figure)


def _models_figure(classic, deep):
    rows = [(name, [row["macro_f1"]], BLUE) for name, row in classic.items()]
    rows += [(d["name"], [r["macro_f1"] for r in d["runs"]], ORANGE) for d in deep]
    rows.sort(key=lambda row: np.mean(row[1]))
    figure, axis = plt.subplots(figsize=(7.6, 4.4))
    for y, (name, scores, colour) in enumerate(rows):
        mean = np.mean(scores)
        axis.barh(y, mean, height=0.55, color=colour)
        if len(scores) > 1:
            axis.plot(scores, [y] * len(scores), "o", ms=6, color="white", mec=INK, mew=1.2)
        axis.text(max(scores) + 0.012, y, f"{mean:.3f}", va="center")
    axis.set_yticks(range(len(rows)), [r[0] for r in rows])
    axis.set(xlim=(0, 0.88), xlabel="Macro-F1 on the test set")
    axis.xaxis.grid(True, color=GRID)
    axis.set_axisbelow(True)
    axis.tick_params(length=0)
    handles = [plt.Rectangle((0, 0), 1, 1, color=BLUE), plt.Rectangle((0, 0), 1, 1, color=ORANGE),
               plt.Line2D([], [], marker="o", ls="", color="white", mec=INK, mew=1.2)]
    axis.legend(handles, ["Classic", "Deep learning (mean of 3 seeds)", "One seed"], frameon=False,
                loc="upper center", bbox_to_anchor=(0.4, 1.12), ncol=3)
    _save(figure, "models")


def _confusion_figure(pairs):
    figure, axes = plt.subplots(1, len(pairs), figsize=(4.1 * len(pairs), 3.9), sharey=True)
    for axis, (title, table) in zip(axes, pairs):
        table = np.asarray(table)
        share = table / table.sum(axis=1, keepdims=True)
        axis.imshow(share, cmap=BLUES, vmin=0, vmax=1)
        for i in range(3):
            for j in range(3):
                axis.text(j, i, f"{share[i, j]:.0%}\n{table[i, j]}", ha="center", va="center",
                          color="white" if share[i, j] > 0.6 else INK)
        axis.set_title(title)
        axis.set_xticks(range(3), LABELS)
        axis.set_yticks(range(3), LABELS)
        axis.set_xlabel("Predicted")
        axis.tick_params(length=0)
        axis.spines[:].set_visible(False)
    axes[0].set_ylabel("True label")
    _save(figure, "confusion")


def _curve_figure(rows):
    figure, axis = plt.subplots(figsize=(7.2, 3.8))
    sizes = sorted({r["size"] for r in rows})
    for name, colour, offset in (("Linear SVM", BLUE, 7), ("TextCNN", ORANGE, -14)):
        scores = np.array([[r["macro_f1"] for r in rows if r["model"] == name and r["size"] == s] for s in sizes])
        axis.plot(sizes, scores.mean(1), "-", lw=2, marker="o", ms=7, color=colour, mec="white", mew=1.5, label=name)
        axis.fill_between(sizes, scores.min(1), scores.max(1), color=colour, alpha=0.15, lw=0)
        axis.annotate(f"{scores.mean(1)[-1]:.3f}", (sizes[-1], scores.mean(1)[-1]), (6, offset), textcoords="offset points")
    axis.set_xscale("log", base=2)
    axis.set_xticks(sizes, [f"{s:,}" for s in sizes])
    axis.minorticks_off()
    axis.set(xlabel="Training sentences (log scale)", ylabel="Macro-F1 on the test set", ylim=(0.55, 0.8))
    axis.yaxis.grid(True, color=GRID)
    axis.legend(frameon=False, loc="upper left")
    _save(figure, "learning_curve")


def _slices(test, models):
    """Accuracy on simple groups of sentences: by length and by the contrast word "nhưng"."""
    length = np.array([len(t.split()) for t in test.texts])
    has_but = np.array([" nhưng " in f" {t} " for t in test.texts])
    truth = np.array(test.labels)
    groups = {"1-5 words": length <= 5, "6-15 words": (length > 5) & (length <= 15), "16+ words": length > 15,
              'contains "nhưng" (but)': has_but, 'without "nhưng"': ~has_but}
    return {g: {"sentences": int(mask.sum()), **{n: float((p[mask] == truth[mask]).mean()) for n, p in models.items()}}
            for g, mask in groups.items()}


def build(out, load, save, test):
    classic, deep = load("classic"), [load("cnn"), load("gru")]
    best_classic = max(classic, key=lambda name: classic[name]["val_macro_f1"])
    svm = classic[best_classic]
    _models_figure(classic, deep)
    gru_runs = deep[1]["runs"]
    gru_best = max(gru_runs, key=lambda r: r["val_macro_f1"])  # chosen on validation, not on test
    _confusion_figure([(best_classic, svm["confusion"]), (f"BiGRU + attention, seed {gru_best['seed']}", gru_best["confusion"])])
    if (out / "curve.json").exists():
        _curve_figure(load("curve"))

    truth = test.labels
    tests = {}
    for d in deep:
        for run in d["runs"]:
            tests[f"{d['name']} seed {run['seed']} vs {best_classic}"] = {
                **mcnemar(truth, run["predictions"], svm["predictions"]),
                **bootstrap_macro_f1_difference(truth, run["predictions"], svm["predictions"])}
    everyone = np.array([row["predictions"] for name, row in classic.items() if name != "Majority class"]
                        + [run["predictions"] for d in deep for run in d["runs"]])
    all_wrong = np.flatnonzero((everyone != np.array(truth)).all(axis=0))
    summary = {
        "best_classic": best_classic, "tests": tests,
        "slices": _slices(test, {best_classic: np.array(svm["predictions"]), "BiGRU": np.array(gru_best["predictions"])}),
        "all_wrong": {"count": len(all_wrong), "by_label": np.bincount(np.array(truth)[all_wrong], minlength=3).tolist(),
                      # Row numbers only: the sentences belong to the corpus, which is not redistributed here.
                      "rows": [{"test_row": int(i), "label": LABELS[truth[i]],
                                "votes": np.bincount(everyone[:, i], minlength=3).tolist()} for i in all_wrong]},
    }
    save("summary", summary)

    print("| Model | Validation macro-F1 | Test macro-F1 | Test accuracy | Weighted F1 | F1 neg / neu / pos | Fit (s) |\n|---|---|---|---|---|---|---|")
    for name, r in classic.items():
        print(f"| {name} | {r['val_macro_f1']:.3f} | {r['macro_f1']:.3f} | {r['accuracy']:.3f} | {r['weighted_f1']:.3f} | "
              f"{' / '.join(f'{v:.2f}' for v in r['f1_per_class'])} | {r['fit_seconds']:.1f} |")
    for d in deep:
        def mean(key):
            return np.mean([r[key] for r in d["runs"]], axis=0)
        spread = np.std([r["macro_f1"] for r in d["runs"]], ddof=1)
        print(f"| {d['name']} (3 seeds) | {mean('val_macro_f1'):.3f} | {mean('macro_f1'):.3f} ± {spread:.3f} | {mean('accuracy'):.3f} | "
              f"{mean('weighted_f1'):.3f} | {' / '.join(f'{v:.2f}' for v in mean('f1_per_class'))} | {mean('fit_seconds'):.0f} |")
    for name, t in tests.items():
        print(f"{name}: only DL right {t['only_a']}, only SVM right {t['only_b']}, McNemar p={t['p']:.2g}; "
              f"macro-F1 diff {t['difference']:+.3f} [{t['low']:+.3f}, {t['high']:+.3f}]")
    print(summary["slices"])
    print("all models wrong:", len(all_wrong), summary["all_wrong"]["by_label"])
