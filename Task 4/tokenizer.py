"""Shared Amharic tokeniser (Task 1 rules R1 to R3) and the D9 merge lexicon.

Used by the Task 4 tagger and meant for the GPAC pipeline (Task 6), so raw
text is always tokenised the same way (rule R10).

Rules, from Task 1/Task1_Decisions_and_Plan.md:
  R1  Split on whitespace. Split the punctuation characters  ። ! ፣ ፤ " / ፡
      off the edges of a word into their own tokens. Interior characters,
      and hyphens anywhere (WIC keeps ስነ- whole), are not split.
  R2  Merge adjacent words that form a spaced unit seen in training
      (e.g. ምክር ቤት), greedy longest match, at most `max_len` words. A unit
      is kept only if WIC usually writes it as one token (`min_share`).
      Both settings are tuned on validation.
  R3  A sentence ends after ። or !, which stays its last token.
  R7  No other normalisation.

Order: edge punctuation is split off before merging, so that a unit at the
end of a sentence (ኪሎ ሜትር።) still merges. For words without edge
punctuation this is the same as merging first.

Build the lexicon (training split only; max_len tuned on validation):
    python "Task 4/tokenizer.py"
"""
import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DATA = ROOT / "Task 1" / "Output"
LEXICON_PATH = HERE / "Output" / "merge_lexicon.json"

EDGE_PUNCT = set('።!፣፤"/፡')  # R1
SENTENCE_END = {"።", "!"}    # R3
MAX_LENGTHS = [1, 2, 3, 4, 5, 6]  # 1 = no merging; 6 = longest unit in train
# keep a unit only if WIC writes it as one token at least this share of the
# times its words occur together in training (0 = keep every unit)
MIN_SHARES = [0.0, 0.5, 0.67, 0.8, 0.9]


# ---------------------------------------------------------------- R1

def split_edges(word):
    """Split R1 punctuation off both edges of one whitespace-separated word."""
    before, after = [], []
    while len(word) > 1 and word[0] in EDGE_PUNCT:
        before.append(word[0])
        word = word[1:]
    while len(word) > 1 and word[-1] in EDGE_PUNCT:
        after.append(word[-1])
        word = word[:-1]
    return before + [word] + after[::-1]


# ---------------------------------------------------------------- R2

class MergeLexicon:
    """Spaced units from training, stored as tuples of their words."""

    def __init__(self, units, max_len):
        self.max_len = max_len
        self.units = {tuple(u.split(" ")) for u in units
                      if 2 <= len(u.split(" ")) <= max_len}

    def merge(self, tokens):
        """Greedy longest-match merge of adjacent tokens."""
        out, i = [], 0
        while i < len(tokens):
            for n in range(min(self.max_len, len(tokens) - i), 1, -1):
                if tuple(tokens[i:i + n]) in self.units:
                    out.append(" ".join(tokens[i:i + n]))
                    i += n
                    break
            else:
                out.append(tokens[i])
                i += 1
        return out

    @classmethod
    def load(cls, path=LEXICON_PATH):
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(data["units"], data["max_len"])


# ---------------------------------------------------------------- R1 + R2 + R3

def tokenize(text, lexicon=None):
    """Raw text -> list of sentences, each a list of tokens."""
    tokens = [piece for word in text.split() for piece in split_edges(word)]
    sentences, current = [], []
    for token in tokens:
        current.append(token)
        if token in SENTENCE_END:
            sentences.append(current)
            current = []
    if current:
        sentences.append(current)
    if lexicon is not None:
        sentences = [lexicon.merge(s) for s in sentences]
    return sentences


# ---------------------------------------------------------------- building

def read_sentences(path):
    """Ordered (word, tag) sentences from a Task 1 TSV (CSV-quoted)."""
    sentences, last = [], None
    with open(path, encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            if row["sentence_id"] != last:
                sentences.append([])
                last = row["sentence_id"]
            sentences[-1].append((row["word"], row["tag"]))
    return sentences


def spaced_units(sentences):
    """Spaced training tokens whose parts survive R1 unchanged."""
    counts = Counter(w for s in sentences for w, _ in s if " " in w)
    return {u: c for u, c in counts.items()
            if all(split_edges(part) == [part] for part in u.split(" "))}


def unit_shares(sentences, units):
    """For each unit: how often WIC writes it as one token, out of all the
    times its words appear next to each other in training.

    ዋልታ ኢንፎርሜሽን ማእከል is one token once but three tokens 121 times, so
    merging it would usually be wrong.
    """
    keys = {tuple(u.split(" ")): u for u in units}
    lengths = sorted({len(k) for k in keys})
    apart = Counter()
    for s in sentences:
        words = [w for w, _ in s]
        for n in lengths:
            for i in range(len(words) - n + 1):
                key = tuple(words[i:i + n])
                if key in keys:
                    apart[keys[key]] += 1
    return {u: c / (c + apart[u]) for u, c in units.items()}


def agreement(sentences, lexicon):
    """How well tokenising the plain text reproduces WIC's gold tokens.

    Each gold sentence is joined with spaces and tokenised again. Tokens are
    compared as character spans: precision, recall, F1 and exact sentences.
    """
    tp = n_pred = n_gold = exact = 0
    for s in sentences:
        gold = [w for w, _ in s]
        pred = [t for sent in tokenize(" ".join(gold), lexicon) for t in sent]

        def spans(tokens):
            out, pos = set(), 0
            for t in tokens:
                length = len(t.replace(" ", ""))
                out.add((pos, pos + length))
                pos += length
            return out

        g, p = spans(gold), spans(pred)
        tp += len(g & p)
        n_gold += len(g)
        n_pred += len(p)
        exact += g == p
    precision, recall = tp / n_pred, tp / n_gold
    return {
        "precision": precision,
        "recall": recall,
        "f1": 2 * precision * recall / (precision + recall),
        "exact_sentences": exact / len(sentences),
    }


def build(data=DATA, out=LEXICON_PATH):
    train = read_sentences(Path(data) / "train.tsv")
    validation = read_sentences(Path(data) / "validation.tsv")
    units = spaced_units(train)
    shares = unit_shares(train, units)
    rows = []
    for min_share in MIN_SHARES:
        kept = [u for u in units if shares[u] >= min_share]
        for max_len in MAX_LENGTHS:
            scores = agreement(validation, MergeLexicon(kept, max_len))
            rows.append({"min_share": min_share, "max_len": max_len,
                         "units": len(kept), **scores})
            print(f"min_share={min_share} max_len={max_len}: "
                  f"F1={scores['f1']:.4%} exact sentences={scores['exact_sentences']:.2%}")
    # best F1; ties go to the simpler setting (shorter units, fewer units)
    best = max(rows, key=lambda r: (round(r["f1"], 10), -r["max_len"], r["min_share"]))
    kept = sorted(u for u in units if shares[u] >= best["min_share"])
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({
        "source": "Task 1/Output/train.tsv (spaced tokens only)",
        "tuned_on": "validation",
        "max_len": best["max_len"],
        "min_share": best["min_share"],
        "n_units": len(kept),
        "units": kept,
    }, ensure_ascii=False, indent=1), encoding="utf-8")
    units = kept
    with open(out.parent / "lexicon_tuning.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"chose min_share={best['min_share']} max_len={best['max_len']} "
          f"({len(units)} units); wrote {out}")
    return rows, best


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description="Build the D9 merge lexicon.")
    ap.add_argument("--data", type=Path, default=DATA)
    ap.add_argument("--out", type=Path, default=LEXICON_PATH)
    args = ap.parse_args()
    build(args.data, args.out)


if __name__ == "__main__":
    main()
