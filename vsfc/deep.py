"""Neural models trained from random embeddings (no pretrained weights)."""
from __future__ import annotations

import copy
import time
from collections import Counter

import numpy as np
import torch
from sklearn.metrics import f1_score
from torch import nn

PAD, UNK = 0, 1


class Vocabulary:
    def __init__(self, texts, min_count: int = 2):
        counts = Counter(w for t in texts for w in t.split())
        self.index = {w: i + 2 for i, w in enumerate(sorted(w for w, c in counts.items() if c >= min_count))}

    def __len__(self) -> int:
        return len(self.index) + 2

    def encode(self, texts, max_len: int = 64) -> torch.Tensor:
        out = torch.zeros(len(texts), max_len, dtype=torch.long)
        for row, text in enumerate(texts):
            ids = [self.index.get(w, UNK) for w in text.split()[:max_len]]
            out[row, :len(ids)] = torch.tensor(ids, dtype=torch.long)
        return out


class TextCNN(nn.Module):
    """Kim (2014): parallel convolutions over n-grams, then max-over-time pooling."""

    def __init__(self, vocab_size, dim=128, channels=128, widths=(1, 2, 3, 4), dropout=0.5, classes=3):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, dim, padding_idx=PAD)
        self.convs = nn.ModuleList(nn.Conv1d(dim, channels, w) for w in widths)
        self.drop = nn.Dropout(dropout)
        self.out = nn.Linear(channels * len(widths), classes)

    def forward(self, x):
        e = self.drop(self.embed(x)).transpose(1, 2)
        pooled = [torch.relu(conv(e)).amax(dim=2) for conv in self.convs]
        return self.out(self.drop(torch.cat(pooled, dim=1)))


class BiGRU(nn.Module):
    """Bidirectional GRU with additive attention; padding is masked out."""

    def __init__(self, vocab_size, dim=128, hidden=96, dropout=0.5, classes=3):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, dim, padding_idx=PAD)
        self.gru = nn.GRU(dim, hidden, batch_first=True, bidirectional=True)
        self.score = nn.Sequential(nn.Linear(2 * hidden, 64), nn.Tanh(), nn.Linear(64, 1))
        self.drop = nn.Dropout(dropout)
        self.out = nn.Linear(2 * hidden, classes)

    def forward(self, x):
        mask = x.ne(PAD)
        lengths = mask.sum(1).clamp(min=1).cpu()
        packed = nn.utils.rnn.pack_padded_sequence(
            self.drop(self.embed(x)), lengths, batch_first=True, enforce_sorted=False)
        h, _ = nn.utils.rnn.pad_packed_sequence(self.gru(packed)[0], batch_first=True, total_length=x.shape[1])
        a = self.score(h).squeeze(-1).masked_fill(~mask, -1e9).softmax(dim=1)
        return self.out(self.drop((a.unsqueeze(-1) * h).sum(dim=1)))


ARCHITECTURES = {"TextCNN": TextCNN, "BiGRU + attention": BiGRU}


class NeuralClassifier:
    """Training loop with class weights and early stopping on validation macro-F1."""

    def __init__(self, architecture: str, seed=0, epochs=15, patience=3, lr=1e-3, batch_size=64):
        self.architecture, self.seed, self.epochs = architecture, seed, epochs
        self.patience, self.lr, self.batch_size = patience, lr, batch_size

    def fit(self, train, val) -> "NeuralClassifier":
        torch.manual_seed(self.seed)
        self.vocab = Vocabulary(train.texts)
        self.net = ARCHITECTURES[self.architecture](len(self.vocab))
        x, y = self.vocab.encode(train.texts), torch.tensor(train.labels)
        counts = torch.bincount(y, minlength=3).float()
        # Square root softens the 12:1 imbalance; the full ratio made training unstable.
        loss_fn = nn.CrossEntropyLoss(weight=(counts.sum() / (3 * counts)).sqrt(), label_smoothing=0.05)
        optimiser = torch.optim.AdamW(self.net.parameters(), lr=self.lr, weight_decay=1e-2)
        best, best_state, stale = -1.0, None, 0
        self.history_ = []
        start = time.perf_counter()
        for epoch in range(self.epochs):
            self.net.train()
            total = 0.0
            for rows in torch.randperm(len(y)).split(self.batch_size):
                optimiser.zero_grad()
                loss = loss_fn(self.net(x[rows]), y[rows])
                loss.backward()
                nn.utils.clip_grad_norm_(self.net.parameters(), 1.0)
                optimiser.step()
                total += loss.item() * len(rows)
            score = f1_score(val.labels, self.predict(val.texts), average="macro")
            self.history_.append({"epoch": epoch + 1, "loss": total / len(y), "val_macro_f1": score})
            if score > best:
                best, best_state, stale = score, copy.deepcopy(self.net.state_dict()), 0
            else:
                stale += 1
                if stale >= self.patience:
                    break
        self.net.load_state_dict(best_state)
        self.val_macro_f1_, self.fit_seconds_ = best, time.perf_counter() - start
        return self

    @property
    def n_parameters(self) -> int:
        return sum(p.numel() for p in self.net.parameters())

    @torch.no_grad()
    def predict(self, texts) -> np.ndarray:
        self.net.eval()
        x = self.vocab.encode(texts)
        return torch.cat([self.net(part).argmax(1) for part in x.split(512)]).numpy()
