# Vietnamese Student Feedback Sentiment

Course assignment for **CO3117 Machine Learning, HK251**, Ho Chi Minh City University of Technology.

Given one sentence of student feedback in Vietnamese, predict *negative*, *neutral* or *positive*. The project compares eight classic pipelines and a majority baseline with two neural networks on the public UIT-VSFC corpus. Naive Bayes and softmax regression are written from scratch in NumPy.

![Macro-F1 of every model](docs/figures/models.png)

**Result.** A BiGRU with attention scores best (macro-F1 0.764 ± 0.017 over three seeds). A linear SVM scores 0.752 and trains in 0.6 seconds. On this test set the difference is too small to be reliable, so the SVM is the model I would deploy. The full reasoning is in [docs/REPORT.md](docs/REPORT.md) ([PDF](docs/REPORT.pdf)).

## Run it

Python 3.11 or newer. No GPU needed.

```bash
pip install -r requirements.txt
python -m pytest            # 6 tests, about 20 s
python run.py classic       # about 2 min; downloads the corpus the first time
python run.py cnn           # about 8 min on a laptop CPU
python run.py gru           # about 15 min
python run.py curve         # about 13 min, learning curve
python run.py report        # tables, significance tests and figures
```

The parts are independent. Results are saved in `results/`, so `report` works without training again.

| Path | Content |
|---|---|
| `vsfc/data.py` | download, checks and normalisation |
| `vsfc/scratch.py` | Naive Bayes and softmax regression in NumPy |
| `vsfc/classic.py` | pipelines and hyper-parameter selection on the validation set |
| `vsfc/deep.py` | TextCNN, BiGRU with attention, training loop |
| `vsfc/evaluate.py` | metrics, McNemar test, paired bootstrap |
| `vsfc/report.py` | figures, tables, error analysis |

## Data

[UIT-VSFC](https://huggingface.co/datasets/uitnlp/vietnamese_students_feedback) (Nguyen et al., KSE 2018). The corpus is **not** stored here; `run.py` downloads it from the links its authors publish.

## About this repository

A personal rework after the course ended, not the group submission. Written with AI assistance (Claude Code).
