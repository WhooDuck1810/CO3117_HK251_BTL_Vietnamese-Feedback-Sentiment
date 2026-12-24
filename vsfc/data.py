"""Download and load UIT-VSFC (Vietnamese Students' Feedback Corpus).

The corpus is not redistributed in this repository. The links are the ones its
authors publish through the Hugging Face loader `uitnlp/vietnamese_students_feedback`.
"""
from __future__ import annotations

import re
import urllib.request
from dataclasses import dataclass
from pathlib import Path

LABELS = ["negative", "neutral", "positive"]
DATA_DIR = Path(__file__).resolve().parent.parent / "data"

_IDS = {
    "train": ("1nzak5OkrheRV1ltOGCXkT671bmjODLhP", "1ye-gOZIBqXdKOoi_YxvpT6FeRNmViPPv"),
    "val": ("1sMJSR3oRfPc3fe1gK-V3W5F24tov_517", "1GiY1AOp41dLXIIkgES4422AuDwmbUseL"),
    "test": ("1aNMOeZZbNwSRkjyCWAGtNCMa3YrshR-n", "1vkQS5gI0is4ACU58-AbWusnemw7KZNfO"),
}
EXPECTED_SIZE = {"train": 11426, "val": 1583, "test": 3166}


@dataclass(frozen=True)
class Split:
    texts: list[str]
    labels: list[int]

    def __len__(self) -> int:
        return len(self.texts)


def _fetch(file_id: str, target: Path) -> None:
    url = f"https://drive.google.com/uc?id={file_id}&export=download"
    with urllib.request.urlopen(url, timeout=60) as response:
        body = response.read()
    if body.lstrip()[:1] == b"<":
        raise RuntimeError(f"Google Drive returned a web page instead of {target.name}; try again later.")
    target.write_bytes(body)


def download(data_dir: Path = DATA_DIR) -> None:
    data_dir.mkdir(parents=True, exist_ok=True)
    for split, (sentences, sentiments) in _IDS.items():
        for kind, file_id in (("sents", sentences), ("sentiments", sentiments)):
            target = data_dir / f"{split}.{kind}.txt"
            if not target.exists():
                _fetch(file_id, target)


_PERSON = re.compile(r"\bwzjwz\d+\b")


def normalise(text: str) -> str:
    """Tidy whitespace and merge anonymised names.

    The corpus is already lower-cased and tokenised. Lecturer names were replaced
    by ids such as `wzjwz208`; keeping the ids apart would let a model memorise
    individual lecturers, so they all become one `person` token.
    """
    return " ".join(_PERSON.sub("person", text.lower()).split())


def load_split(split: str, data_dir: Path = DATA_DIR) -> Split:
    def lines(kind: str) -> list[str]:
        raw = (data_dir / f"{split}.{kind}.txt").read_text(encoding="utf-8")
        return raw.rstrip("\n").split("\n")

    texts = [normalise(t) for t in lines("sents")]
    labels = [int(v) for v in lines("sentiments")]
    if len(texts) != len(labels):
        raise ValueError(f"{split}: {len(texts)} sentences but {len(labels)} labels")
    if len(texts) != EXPECTED_SIZE[split]:
        raise ValueError(f"{split}: expected {EXPECTED_SIZE[split]} rows, found {len(texts)}")
    return Split(texts, labels)


def load_all(data_dir: Path = DATA_DIR) -> dict[str, Split]:
    download(data_dir)
    return {name: load_split(name, data_dir) for name in _IDS}
