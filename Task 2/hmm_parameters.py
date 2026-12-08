"""Task 2: estimate the HMM parameters (pi, A, B) for the Amharic POS tagger.

Run:  python hmm_parameters.py
Reads train.tsv and validation.tsv from ../Task 1/Output, writes to ./Output.
The test set is never opened here. Nothing is random, so no seed is needed.
"""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np

from word_lookup import UNK, Lookup, unk_classes

HERE = Path(__file__).resolve().parent
ALPHAS = [1.0, 0.1, 0.01, 0.001, 0.0001, 0.00001]
KS = [1, 2]
MIN_CLASS_COUNT = 10  # an unknown-word class needs this many rare training tokens


# ---------------------------------------------------------------- data

def read_sentences(path):
    """Return a list of sentences, each an ordered list of (word, tag).

    The files use CSV quoting (a lone " is stored as four quotes), so they
    must be read with a CSV parser, not line.split("\\t").
    """
    sentences, last_id = [], None
    with open(path, encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            if row["sentence_id"] != last_id:
                sentences.append([])
                last_id = row["sentence_id"]
            sentences[-1].append((row["word"], row["tag"]))
    return sentences


def build_lookup(train, k, mode):
    """Known words are those seen more than k times in training.

    mode "single":  every other word becomes <UNK>.
    mode "classes": other words go to a class based on their form; <UNK> is
                    kept for words that fit no class.
    """
    freq = Counter(w for s in train for w, _ in s)
    known = sorted(w for w, c in freq.items() if c > k)
    classes = []
    if mode == "classes":
        size = Counter()
        for w, c in freq.items():
            if c <= k:
                for name in unk_classes(w):
                    size[name] += c
        classes = sorted(name for name, n in size.items() if n >= MIN_CLASS_COUNT)
    return Lookup(known, classes + [UNK])


# ---------------------------------------------------------------- counting

def count_events(train, tags, lookup):
    """Raw counts of sentence starts, tag pairs and (tag, word) pairs."""
    t_id = {t: i for i, t in enumerate(tags)}
    start = np.zeros(len(tags))
    trans = np.zeros((len(tags), len(tags)))
    emit = np.zeros((len(tags), len(lookup.symbols)))
    for sentence in train:
        ids = [t_id[t] for _, t in sentence]
        start[ids[0]] += 1
        for prev, cur in zip(ids, ids[1:]):  # pairs inside one sentence only
            trans[prev, cur] += 1
        for (word, _), t in zip(sentence, ids):
            emit[t, lookup.index(word)] += 1
    return start, trans, emit


# ---------------------------------------------------------------- smoothing

def add_alpha(counts, alpha):
    """(count + alpha) / (row total + alpha * number of outcomes).

    Outcomes: |T| for pi and A; for B, |V| + the number of unknown-word
    symbols (1 in single mode, as in the spec). Row totals are: sentences (pi),
    occurrences of t' that have a successor (A), occurrences of t (B).
    """
    total = counts.sum(axis=-1, keepdims=True)
    return (counts + alpha) / (total + alpha * counts.shape[-1])


def estimate(counts, alpha):
    return tuple(add_alpha(c, alpha) for c in counts)


# ---------------------------------------------------------------- tuning

def decode(obs, log_pi, log_A, log_B):
    """Minimal Viterbi, used only to score alpha and k on validation.

    The project's official decoder is Task 3.
    """
    score = log_pi + log_B[:, obs[0]]
    back = []
    for o in obs[1:]:
        cand = score[:, None] + log_A
        back.append(cand.argmax(axis=0))
        score = cand.max(axis=0) + log_B[:, o]
    path = [int(score.argmax())]
    for b in reversed(back):
        path.append(int(b[path[-1]]))
    return path[::-1]


def evaluate(sentences, tags, lookup, params):
    """Token accuracy: overall, known words, unknown words."""
    logs = [np.log(p) for p in params]
    hit, total = Counter(), Counter()
    for sentence in sentences:
        obs = [lookup.index(w) for w, _ in sentence]
        for o, (_, gold), p in zip(obs, sentence, decode(obs, *logs)):
            group = "known" if o < lookup.n_known else "unknown"
            total[group] += 1
            hit[group] += tags[p] == gold
    n = sum(total.values())
    return {
        "accuracy": sum(hit.values()) / n,
        "known_accuracy": hit["known"] / total["known"],
        "unknown_accuracy": hit["unknown"] / total["unknown"],
        "unknown_share": total["unknown"] / n,
    }


def baseline_accuracy(train, validation, min_freq):
    """Most-frequent-tag baseline; words seen fewer than min_freq times are unknown."""
    by_word, by_tag = {}, Counter()
    for sentence in train:
        for w, t in sentence:
            by_word.setdefault(w, Counter())[t] += 1
            by_tag[t] += 1
    default = by_tag.most_common(1)[0][0]
    best = {w: c.most_common(1)[0][0] for w, c in by_word.items()
            if sum(c.values()) >= min_freq}
    pairs = [p for s in validation for p in s]
    return sum(best.get(w, default) == t for w, t in pairs) / len(pairs)


# ---------------------------------------------------------------- output

def write_csv(path, header, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)


def plot_transitions(A, tags, order, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    names = [tags[i] for i in order]
    M = A[np.ix_(order, order)]
    cmap = LinearSegmentedColormap.from_list("blue", ["#f7fafd", "#6da7ec", "#0d366b"])
    fig, ax = plt.subplots(figsize=(13, 12))
    im = ax.imshow(M, cmap=cmap, vmin=0, vmax=M.max())
    ax.set_xticks(range(len(names)), names, rotation=90)
    ax.set_yticks(range(len(names)), names)
    ax.set_xlabel("Current tag t")
    ax.set_ylabel("Previous tag t′")
    ax.set_title("Transition probabilities P(t | t′), smoothed\n"
                 "Tags ordered by training frequency; values of 0.10 or more are printed")
    for i, j in zip(*np.where(M >= 0.10)):
        ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=7,
                color="white" if M[i, j] > 0.5 * M.max() else "#1a1a1a")
    ax.tick_params(length=0)
    for side in ax.spines.values():
        side.set_visible(False)
    fig.colorbar(im, shrink=0.7, label="Probability")
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def save_all(out, tags, lookup, counts, params, best, grid, baselines):
    start, trans, emit = counts
    pi, A, B = params
    words, n = lookup.symbols, lookup.n_known
    by_freq = np.argsort(-emit.sum(axis=1), kind="stable")

    # Parameters for Tasks 3-6.
    np.savez_compressed(out / "hmm_params.npz", pi=pi, A=A, B=B)
    meta = {"unk_mode": best["unk_mode"], "alpha": best["alpha"], "k": best["k"],
            "tags": tags, "known_words": words[:n], "unk_classes": words[n:]}
    (out / "hmm_meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=0) + "\n", encoding="utf-8")

    # Readable tables.
    write_csv(out / "pi.csv", ["tag", "sentences_starting", "pi_mle", "pi_smoothed"],
              [[tags[i], int(start[i]), f"{start[i] / start.sum():.6f}", f"{pi[i]:.6e}"]
               for i in np.argsort(-start, kind="stable")])
    write_csv(out / "A.csv", ["prev_tag"] + tags,
              [[t] + [f"{p:.6e}" for p in row] for t, row in zip(tags, A)])
    write_csv(out / "A_counts.csv", ["prev_tag"] + tags,
              [[t] + [int(c) for c in row] for t, row in zip(tags, trans)])
    write_csv(out / "B_full.csv", ["word"] + tags,
              [[w] + [f"{p:.6e}" for p in col] for w, col in zip(words, B.T)])
    top = []
    for i in by_freq:
        ranked = np.argsort(-emit[i, :n], kind="stable")[:10]
        seen = [j for j in ranked if emit[i, j] > 0]
        top += [[tags[i], r, words[j], int(emit[i, j]), f"{B[i, j]:.6e}"]
                for r, j in enumerate(seen, 1)]
    write_csv(out / "B_top_words.csv", ["tag", "rank", "word", "count", "B_smoothed"], top)
    write_csv(out / "B_unk.csv", ["tag", "tag_count", "unk_count", "P_unknown_smoothed"],
              [[tags[i], int(emit[i].sum()), int(emit[i, n:].sum()), f"{B[i, n:].sum():.6e}"]
               for i in by_freq])
    unk = emit[:, n:]
    write_csv(out / "unk_classes.csv", ["class", "train_tokens", "top_tag", "top_tag_share"],
              [[words[n + j], int(unk[:, j].sum()), tags[unk[:, j].argmax()],
                f"{unk[:, j].max() / unk[:, j].sum():.4f}"]
               for j in np.argsort(-unk.sum(axis=0), kind="stable")])
    write_csv(out / "baseline_validation.csv", ["known_words", "accuracy"],
              [[name, f"{acc:.6f}"] for name, acc in baselines])
    write_csv(out / "tuning_results.csv", list(grid[0]),
              [[f"{v:.6f}" if key.endswith(("accuracy", "share")) else v
                for key, v in row.items()] for row in grid])
    plot_transitions(A, tags, by_freq, out / "A_heatmap.png")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", type=Path, default=HERE.parent / "Task 1" / "Output")
    ap.add_argument("--out", type=Path, default=HERE / "Output")
    ap.add_argument("--single-unk", action="store_true",
                    help="use one <UNK> only (the basic version in the spec)")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    train = read_sentences(args.data / "train.tsv")
    validation = read_sentences(args.data / "validation.tsv")
    tags = sorted({t for s in train for _, t in s})
    print(f"train: {len(train)} sentences, {sum(map(len, train))} tokens, {len(tags)} tags")

    grid, models = [], {}
    for mode in ["single"] if args.single_unk else ["single", "classes"]:
        for k in KS:
            lookup = build_lookup(train, k, mode)
            counts = count_events(train, tags, lookup)
            models[mode, k] = lookup, counts
            for alpha in ALPHAS:
                result = evaluate(validation, tags, lookup, estimate(counts, alpha))
                grid.append({"unk_mode": mode, "k": k, "alpha": alpha,
                             "known_words": lookup.n_known,
                             "unk_symbols": len(lookup.symbols) - lookup.n_known, **result})
                print(f"{mode:<7} k={k} alpha={alpha:<7} accuracy={result['accuracy']:.4f} "
                      f"known={result['known_accuracy']:.4f} "
                      f"unknown={result['unknown_accuracy']:.4f}")
    baselines = [("every training word", baseline_accuracy(train, validation, 1)),
                 ("training words seen at least twice", baseline_accuracy(train, validation, 2))]

    # On a tie max() keeps the first row, i.e. the smaller k and the larger alpha.
    best = max(grid, key=lambda r: r["accuracy"])
    lookup, counts = models[best["unk_mode"], best["k"]]
    params = estimate(counts, best["alpha"])
    for p in params:  # every distribution sums to 1 and has no zeros
        assert np.allclose(p.sum(axis=-1), 1) and (p > 0).all()
    save_all(args.out, tags, lookup, counts, params, best, grid, baselines)
    print(f"chosen: {best['unk_mode']}, k={best['k']}, alpha={best['alpha']}, "
          f"accuracy={best['accuracy']:.4f}; saved to {args.out}")


if __name__ == "__main__":
    main()
