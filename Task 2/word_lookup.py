"""Shared by Tasks 2 to 6: turns words into column numbers of B.

Always use this instead of your own <UNK> mapping, so that tagging treats
unknown words exactly as training did.
"""
import json
from pathlib import Path

import numpy as np

UNK = "<UNK>"


def unk_classes(word):
    """Classes an unknown word may belong to, most specific first.

    Words with a digit:  <UNK:በ+digit> (first character is not a digit), <UNK:digit>
    Other words:         <UNK:በ_ሉ> (first and last character), <UNK:በ_> (first only)
    """
    if not word:
        return []
    if any(ch.isdigit() for ch in word):
        general = "<UNK:digit>"
        return [general] if word[0].isdigit() else [f"<UNK:{word[0]}+digit>", general]
    return [f"<UNK:{word[0]}_{word[-1]}>", f"<UNK:{word[0]}_>"]


class Lookup:
    """Columns of B: the known words first, then the unknown-word classes."""

    def __init__(self, known_words, classes):
        self.symbols = list(known_words) + list(classes)
        self.n_known = len(known_words)
        self.word_id = {w: i for i, w in enumerate(known_words)}
        self.class_id = {c: self.n_known + i for i, c in enumerate(classes)}

    def is_known(self, word):
        return word in self.word_id

    def index(self, word):
        """Column of B for this word."""
        if word in self.word_id:
            return self.word_id[word]
        for c in unk_classes(word):
            if c in self.class_id:
                return self.class_id[c]
        return self.class_id[UNK]

    def symbol(self, word):
        """The word itself if known, otherwise its class, e.g. <UNK:በ_ሉ>."""
        return self.symbols[self.index(word)]


def load_model(folder=Path(__file__).resolve().parent / "Output"):
    """Return pi, A, B (probabilities, not logs), the tag list and the Lookup."""
    folder = Path(folder)
    meta = json.loads((folder / "hmm_meta.json").read_text(encoding="utf-8"))
    with np.load(folder / "hmm_params.npz") as p:
        pi, A, B = p["pi"], p["A"], p["B"]
    return pi, A, B, meta["tags"], Lookup(meta["known_words"], meta["unk_classes"])
