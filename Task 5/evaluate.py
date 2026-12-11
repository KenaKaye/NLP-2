"""Task 5: evaluate the HMM tagger on the WIC test set, against a baseline.

Run from the repository root:
    python "Task 5/evaluate.py"

Loads the saved Task 2 model (no retraining), decodes every test sentence
with the Task 3 Viterbi decoder on WIC's gold tokens, and compares with the
manual tags. Writes tables and the confusion matrix to Task 5/Output and the
report to Task 5/task5_report.md.

The test set is read here only, after every setting (alpha, k, lexicon) was
fixed on validation. The script first re-scores validation, which must give
Task 2's 85.33%, to check that the decoder and model are wired correctly.
Metrics are computed with plain counting (NumPy only).
"""
import csv
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DATA = ROOT / "Task 1" / "Output"
OUT = HERE / "Output"
sys.path.insert(0, str(ROOT / "Task 2"))
sys.path.insert(0, str(ROOT / "Task 3"))

from viterbi import read_sentences, viterbi  # noqa: E402  (Task 3)
from word_lookup import load_model  # noqa: E402  (Task 2)

EXPECTED_VALIDATION = 18104 / 21217  # Task 2 README check value
MIN_SUPPORT = 20  # tags with fewer test tokens are listed but not ranked best/worst


# ---------------------------------------------------------------- systems

def hmm_predict(sentences, model):
    pi, A, B, tags, lookup = model
    log_pi, log_A, log_B = np.log(pi), np.log(A), np.log(B)
    out = []
    for s in sentences:
        obs = [lookup.index(w) for w, _ in s]
        path, *_ = viterbi(obs, log_pi, log_A, log_B)
        out.append([tags[t] for t in path])
    return out


class Baseline:
    """Most frequent training tag per word; unseen words get the most
    frequent tag overall. Every training word counts as known."""

    def __init__(self, train):
        by_word, by_tag = {}, Counter()
        for s in train:
            for w, t in s:
                by_word.setdefault(w, Counter())[t] += 1
                by_tag[t] += 1
        self.default = by_tag.most_common(1)[0][0]
        # ties: most_common keeps first-seen order, so the result is fixed
        self.best = {w: c.most_common(1)[0][0] for w, c in by_word.items()}

    def predict(self, sentences):
        return [[self.best.get(w, self.default) for w, _ in s] for s in sentences]


# ---------------------------------------------------------------- metrics

def per_tag(gold, pred, tags):
    """Precision, recall, F1 and support per tag (0 where undefined)."""
    rows = {}
    for t in tags:
        tp = sum(g == t and p == t for g, p in zip(gold, pred))
        n_pred = sum(p == t for p in pred)
        n_gold = sum(g == t for g in gold)
        prec = tp / n_pred if n_pred else 0.0
        rec = tp / n_gold if n_gold else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        rows[t] = {"precision": prec, "recall": rec, "f1": f1,
                   "support": n_gold, "predicted": n_pred}
    return rows


def summary(gold, pred, groups, tags):
    """Accuracy overall and per vocabulary group, macro and weighted F1.

    Macro F1 averages over tags that occur in the gold or the predicted
    tags (tags absent from both are left out); weighted F1 weights each
    tag's F1 by its gold count.
    """
    stats = per_tag(gold, pred, tags)
    used = [t for t in tags if stats[t]["support"] or stats[t]["predicted"]]
    n = len(gold)
    result = {
        "tokens": n,
        "accuracy": sum(g == p for g, p in zip(gold, pred)) / n,
        "macro_f1": float(np.mean([stats[t]["f1"] for t in used])),
        "weighted_f1": sum(stats[t]["f1"] * stats[t]["support"] for t in tags) / n,
        "tags_in_macro": len(used),
    }
    for name, mask in groups.items():
        idx = [i for i, m in enumerate(mask) if m]
        result[f"{name}_tokens"] = len(idx)
        result[f"{name}_accuracy"] = (
            sum(gold[i] == pred[i] for i in idx) / len(idx) if idx else float("nan"))
    return result, stats


def confusion(gold, pred, tags):
    index = {t: i for i, t in enumerate(tags)}
    m = np.zeros((len(tags), len(tags)), dtype=int)
    for g, p in zip(gold, pred):
        m[index[g], index[p]] += 1
    return m


# ---------------------------------------------------------------- output

def write_csv(path, header, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def plot_confusion(norm, tags, rows_used, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    sub = norm[rows_used]
    fig, ax = plt.subplots(figsize=(13, 9))
    im = ax.imshow(sub, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(tags)), tags, rotation=90, fontsize=8)
    ax.set_yticks(range(len(rows_used)), [tags[i] for i in rows_used], fontsize=8)
    ax.set_xlabel("Predicted tag")
    ax.set_ylabel("Gold tag (test set)")
    ax.set_title("HMM confusion matrix on WIC test, row-normalised")
    for r, i in enumerate(rows_used):
        for j in range(len(tags)):
            if sub[r, j] >= 0.01:
                ax.text(j, r, f"{sub[r, j]:.2f}".lstrip("0"), ha="center", va="center",
                        fontsize=6, color="white" if sub[r, j] > 0.5 else "black")
    fig.colorbar(im, ax=ax, fraction=0.03, label="share of gold row")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def pct(x):
    return f"{x:.2%}"


def table(headers, rows):
    lines = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    lines += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(lines)


# ---------------------------------------------------------------- main

def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    OUT.mkdir(parents=True, exist_ok=True)
    model = load_model()
    tags, lookup = model[3], model[4]
    meta = json.loads((ROOT / "Task 2" / "Output" / "hmm_meta.json").read_text(encoding="utf-8"))

    train = read_sentences(DATA / "train.tsv")
    validation = read_sentences(DATA / "validation.tsv")

    # 1. wiring check on validation (not a design choice)
    vgold = [t for s in validation for _, t in s]
    vpred = [t for s in hmm_predict(validation, model) for t in s]
    vacc = sum(g == p for g, p in zip(vgold, vpred)) / len(vgold)
    print(f"Validation check: {vacc:.4%} (Task 2 reported {EXPECTED_VALIDATION:.4%})")
    if abs(vacc - EXPECTED_VALIDATION) > 1e-9:
        raise SystemExit("Validation accuracy differs from Task 2: model or decoder mismatch")

    # 2. the single test-set evaluation
    test = read_sentences(DATA / "test.tsv")
    words = [w for s in test for w, _ in s]
    gold = [t for s in test for _, t in s]
    hmm = [t for s in hmm_predict(test, model) for t in s]
    baseline = Baseline(train)
    base = [t for s in baseline.predict(test) for t in s]

    in_v = [lookup.is_known(w) for w in words]           # HMM vocabulary V (count > k)
    seen = [w in baseline.best for w in words]             # any training occurrence
    groups = {
        "known": in_v, "unknown": [not k for k in in_v],
        "seen": seen, "unseen": [not s for s in seen],
        "once": [s and not k for s, k in zip(seen, in_v)],  # seen once: <UNK> for the HMM only
    }
    hmm_sum, hmm_tags = summary(gold, hmm, groups, tags)
    base_sum, base_tags = summary(gold, base, groups, tags)

    # per-tag table
    write_csv(OUT / "per_tag_metrics.csv",
              ["tag", "support", "hmm_predicted", "hmm_precision", "hmm_recall", "hmm_f1",
               "baseline_precision", "baseline_recall", "baseline_f1"],
              [[t, hmm_tags[t]["support"], hmm_tags[t]["predicted"],
                *(round(hmm_tags[t][k], 4) for k in ("precision", "recall", "f1")),
                *(round(base_tags[t][k], 4) for k in ("precision", "recall", "f1"))]
               for t in tags])

    # confusion matrix
    m = confusion(gold, hmm, tags)
    row_sum = m.sum(axis=1, keepdims=True)
    norm = np.divide(m, row_sum, out=np.zeros(m.shape), where=row_sum > 0)
    write_csv(OUT / "confusion_counts.csv", ["gold \\ predicted"] + tags,
              [[t] + list(m[i]) for i, t in enumerate(tags)])
    write_csv(OUT / "confusion_row_normalised.csv", ["gold \\ predicted"] + tags,
              [[t] + [round(x, 4) for x in norm[i]] for i, t in enumerate(tags)])
    rows_used = [i for i in range(len(tags)) if row_sum[i, 0] > 0]
    plot_confusion(norm, tags, rows_used, OUT / "confusion_matrix.png")
    off = [(m[i, j], tags[i], tags[j], norm[i, j])
           for i in range(len(tags)) for j in range(len(tags)) if i != j and m[i, j]]
    off.sort(key=lambda x: (-x[0], x[1], x[2]))
    top = off[:5]
    errors = len(gold) - sum(g == p for g, p in zip(gold, hmm))

    # predictions, for error analysis in Task 7
    with open(OUT / "test_predictions.tsv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow(["sentence_id", "position", "word", "gold", "hmm", "baseline", "in_V", "seen_in_train"])
        i = 0
        for sid, s in enumerate(test, 1):
            for pos, (word, g) in enumerate(s, 1):
                w.writerow([sid, pos, word, g, hmm[i], base[i], int(in_v[i]), int(seen[i])])
                i += 1

    results = {"validation_check_accuracy": vacc, "hmm": hmm_sum, "baseline": base_sum,
               "baseline_default_tag": baseline.default,
               "model": {k: meta[k] for k in ("unk_mode", "alpha", "k")},
               "top_confusions": [{"gold": g, "predicted": p, "count": int(c), "row_share": float(r)}
                                  for c, g, p, r in top]}
    (OUT / "results.json").write_text(json.dumps(results, indent=1), encoding="utf-8")

    write_report(hmm_sum, base_sum, hmm_tags, base_tags, top, errors, baseline.default,
                 meta, vacc, tags)
    print(f"HMM test accuracy {pct(hmm_sum['accuracy'])}, macro F1 {hmm_sum['macro_f1']:.4f}; "
          f"baseline {pct(base_sum['accuracy'])}, macro F1 {base_sum['macro_f1']:.4f}")
    print(f"Wrote {OUT} and {HERE / 'task5_report.md'}")


def write_report(h, b, ht, bt, top, errors, default, meta, vacc, tags):
    ranked = sorted((t for t in tags if ht[t]["support"] >= MIN_SUPPORT),
                    key=lambda t: -ht[t]["f1"])
    rare = [t for t in tags if 0 < ht[t]["support"] < MIN_SUPPORT]
    absent = [t for t in tags if ht[t]["support"] == 0]

    def tag_row(t):
        r = ht[t]
        return [t, r["support"], f"{r['precision']:.3f}", f"{r['recall']:.3f}",
                f"{r['f1']:.3f}", f"{bt[t]['f1']:.3f}"]

    md = [
        "# Task 5: evaluation on the WIC test set",
        "",
        "Produced by `python \"Task 5/evaluate.py\"`. Every number below is computed by that script.",
        "",
        "## Setup",
        "",
        f"- **Model:** the saved Task 2 HMM (α = {meta['alpha']}, k = {meta['k']}, "
        f"unknown-word mode `{meta['unk_mode']}`), decoded with the Task 3 Viterbi code. Nothing is retrained.",
        f"- **Data:** WIC test split from Task 1: {h['tokens']:,} tokens. The gold WIC tokens are "
        "decoded sentence by sentence. The Task 4 tokeniser is not used, so the tokens line up one to one with the gold tags.",
        "- **Test-set use:** α, k and the Task 4 lexicon were all chosen on validation. The test set was used only for this evaluation.",
        f"- **Wiring check:** before reading the test set, the script re-scores validation. It gets "
        f"{pct(vacc)} ({round(vacc * 21217):,} of 21,217), which matches Task 2's reported value.",
        "- **Known vs unknown:** a word is *known* if it is in the HMM vocabulary V, meaning it was seen more than k = 1 times in "
        "training (the words `lookup.is_known` accepts). Words seen once in training were replaced by `<UNK>` classes during "
        "training, so the HMM treats them as unknown too. The baseline knows every training word, so both "
        "splits are shown.",
        "- **Macro F1** averages the per-tag F1 over every tag that occurs in the gold or the predicted test tags. **Weighted F1** "
        "weights each tag's F1 by its number of gold test tokens.",
        "",
        "## Results",
        "",
        "### HMM against the most-frequent-tag baseline",
        "",
        table(["System", "Accuracy", "Macro F1", "Weighted F1"], [
            ["HMM (Viterbi)", pct(h["accuracy"]), f"{h['macro_f1']:.4f}", f"{h['weighted_f1']:.4f}"],
            [f"Baseline (unseen word → {default})", pct(b["accuracy"]), f"{b['macro_f1']:.4f}", f"{b['weighted_f1']:.4f}"],
            ["Difference (HMM − baseline)", f"{(h['accuracy'] - b['accuracy']) * 100:+.2f} pts",
             f"{h['macro_f1'] - b['macro_f1']:+.4f}", f"{h['weighted_f1'] - b['weighted_f1']:+.4f}"],
        ]),
        "",
        "### Accuracy for known and unknown words",
        "",
        table(["Word group", "Tokens", "Share", "HMM accuracy", "Baseline accuracy"], [
            ["All", f"{h['tokens']:,}", "100%", pct(h["accuracy"]), pct(b["accuracy"])],
            ["Known (in V, train count > 1)", f"{h['known_tokens']:,}", pct(h["known_tokens"] / h["tokens"]),
             pct(h["known_accuracy"]), pct(b["known_accuracy"])],
            ["Unknown (not in V → `<UNK>` class)", f"{h['unknown_tokens']:,}", pct(h["unknown_tokens"] / h["tokens"]),
             pct(h["unknown_accuracy"]), pct(b["unknown_accuracy"])],
            ["Seen in training (any count)", f"{h['seen_tokens']:,}", pct(h["seen_tokens"] / h["tokens"]),
             pct(h["seen_accuracy"]), pct(b["seen_accuracy"])],
            ["Never seen in training", f"{h['unseen_tokens']:,}", pct(h["unseen_tokens"] / h["tokens"]),
             pct(h["unseen_accuracy"]), pct(b["unseen_accuracy"])],
            ["Seen exactly once (unknown to the HMM, known to the baseline)", f"{h['once_tokens']:,}",
             pct(h["once_tokens"] / h["tokens"]), pct(h["once_accuracy"]), pct(b["once_accuracy"])],
        ]),
        "",
        "### Precision, recall and F1 per tag (HMM)",
        "",
        f"Sorted by test support. The last column gives the baseline's F1 for comparison. Macro F1 covers {h['tags_in_macro']} tags. "
        + (f"Tags absent from the test set: {', '.join(absent)}." if absent else ""),
        "",
        table(["Tag", "Support", "Precision", "Recall", "F1", "Baseline F1"],
              [tag_row(t) for t in sorted(tags, key=lambda t: (-ht[t]["support"], t)) if ht[t]["support"] or ht[t]["predicted"]]),
        "",
        "Full table: `Output/per_tag_metrics.csv`.",
        "",
        "### Confusion matrix",
        "",
        "Rows are gold tags and columns are predicted tags. Each row is divided by its gold count, so the diagonal is the recall. "
        "Rows for tags absent from the test set are left out of the picture.",
        "",
        "![Row-normalised confusion matrix](Output/confusion_matrix.png)",
        "",
        "Files: `Output/confusion_row_normalised.csv` (row-normalised) and `Output/confusion_counts.csv` (raw counts).",
        "",
        f"**Five most frequent confusions** ({errors:,} HMM errors in total):",
        "",
        table(["#", "Gold tag", "Predicted tag", "Tokens", "Share of gold tag", "Share of all errors"],
              [[i, g, p, c, pct(r), pct(c / errors)] for i, (c, g, p, r) in enumerate(top, 1)]),
        "",
        "## Interpretation",
        "",
        INTERPRETATION.format(
            best=", ".join(f"{t} ({ht[t]['f1']:.2f})" for t in ranked[:5]),
            worst=", ".join(f"{t} ({ht[t]['f1']:.2f}, {ht[t]['support']} tokens)" for t in ranked[::-1][:5]),
            rare=", ".join(f"{t} ({ht[t]['support']})" for t in rare) or "none",
            min_support=MIN_SUPPORT,
            gain=(h["accuracy"] - b["accuracy"]) * 100,
            unseen_h=h["unseen_accuracy"], unseen_b=b["unseen_accuracy"],
            known_h=h["known_accuracy"], known_b=b["known_accuracy"],
            once_n=h["once_tokens"], once_h=h["once_accuracy"], once_b=b["once_accuracy"],
            macro_gain=h["macro_f1"] - b["macro_f1"],
            unk_share=h["unknown_tokens"] / h["tokens"],
            known_acc=h["known_accuracy"], unk_acc=h["unknown_accuracy"],
        ),
        "",
        "Test-set predictions for both systems are saved in `Output/test_predictions.tsv`, for the error analysis in Task 7.",
        "",
    ]
    (HERE / "task5_report.md").write_text("\n".join(md), encoding="utf-8")


# Written after reading the results; the numbers in braces are filled in by the script.
INTERPRETATION = """\
**What the transition model adds.** The HMM beats the most-frequent-tag baseline by {gain:+.2f} accuracy points and \
{macro_gain:+.4f} macro F1. The whole gain comes from words never seen in training: the HMM tags {unseen_h:.1%} of them \
correctly, the baseline {unseen_b:.1%}. The baseline gives every unseen word the same tag (N). The HMM chooses from the \
previous tag, the transition to the next word, and the word's `<UNK>` class (its first and last letter, or a digit). \
On known words the baseline is slightly ahead ({known_h:.1%} against {known_b:.1%}). The word's own most frequent tag \
is already a strong guess there. The transitions fix some ambiguous words, but they overrule a correct lexical choice \
a little more often.

**A cost of k = 1.** {once_n:,} test tokens are words seen exactly once in training. Task 2 chose k = 1 on validation, \
so the HMM has no emission for these words and treats them as unknown ({once_h:.1%} correct). The baseline still knows \
their one training tag and gets {once_b:.1%}. This is why the baseline is slightly ahead on all words seen in training. \
A useful extension would keep each word's own emission even when it is rare, and use the `<UNK>` classes only for words \
never seen.

**Known against unknown words.** Known words reach {known_acc:.1%} accuracy and unknown words only {unk_acc:.1%}. \
Unknown words make up {unk_share:.1%} of the test tokens. Amharic attaches prepositions, conjunctions, articles and \
person markers to the word, so many test word forms never occur in training, even when their stem does. The `<UNK>` \
classes only look at the first and last letter. That catches common prefixes such as በ-/ለ-/የ- (prepositional NP, \
ADJP and similar tags) but not the rest of the word.

**Best tags** (F1, tags with at least {min_support} test tokens): {best}. PUNC is almost a closed list (። ፣ ፤ " /). \
N is the largest class, and the HMM's default for unknown words. The number tags have a clear surface marker: digits, \
and for NUMP a prepositional prefix on the digits (በ2010), which the `<UNK:በ+digit>` class captures.

**Worst tags:** {worst}. The weak tags are mostly the compound tags ending in C (word + attached conjunction) and P \
(word + attached preposition), and the rarer open-class tags. Three things combine. (1) These tags are rare in training, \
so their emission rows are learnt from few examples and smoothing takes a larger share of them. (2) The affix that sets \
them apart, such as -ና "and" or a prepositional prefix, is inside the word. The HMM sees whole word forms, and the \
`<UNK>` classes only look at the first and last letter. (3) Many of these forms are unknown words, and those fall back \
on the class and transition statistics, which favour the frequent tags N, V and NP. Tags with fewer than {min_support} \
test tokens are too rare to rank reliably: {rare}.

**Confusions** (read from `Output/test_predictions.tsv`):

- **VP → NP** and **NP → VP.** Both tags mark a word with a prepositional prefix (በ-, ለ-, ከ-, የ-), on a verb or on a \
noun. Over half of the VP → NP errors are unknown words. Their `<UNK>` class, for example `<UNK:በ_ው>`, records the \
prefix but cannot tell a verb stem from a noun stem, so the more frequent NP wins.
- **VP → VREL.** These are mostly forms starting with የ- or ያ- (የሚገኙ, የቻለው). Both tags mark such forms in WIC, \
depending on the clause they head. The difference depends on context beyond the previous tag, which a first-order HMM \
cannot see.
- **ADJ → N.** These are often titles such as ፕሬዚዳንት and ሚኒስትር, which WIC tags ADJ when they come before a name. \
The same words are tagged N elsewhere, and the previous tag alone does not show which use it is.
- **ADJP → NP.** About half of all ADJP tokens are tagged NP. Both carry the same prefixes, and NP is far more \
frequent, so its transitions and emissions dominate whenever the word is unknown or ambiguous.

All five confusions come from the same two limits: whole-word emissions that cannot see the morphology inside the \
word, and a one-tag history. Task 7 analyses individual examples.
"""


if __name__ == "__main__":
    main()
