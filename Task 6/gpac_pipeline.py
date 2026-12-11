"""Task 6: apply the trained HMM tagger to GPAC.

Run from the repository root (the folder that contains "Task 1" ... "Task 5").

  1. python "Task 6/gpac_pipeline.py" prepare --gpac PATH_TO_GPAC.txt
        samples sentences, tags them with the Task 4 tagger (no retraining) and writes
        Task 6/Output/gpac_sentences.tsv       the sampled sentences (selection record)
        Task 6/Output/gpac_tagged.tsv          APPLICATION output: Sentence ID, Word, Predicted tag
        Task 6/Output/gpac_unknown_stats.json  share of unknown tokens, examples
        Task 6/Output/gpac_manual_template.tsv blank sheet for manual tagging (no predictions shown)
  2. Annotators fill gold_annotator1 / gold_annotator2 in the template; the group agrees
     a gold_final column for every token.
  3. python "Task 6/gpac_pipeline.py" score
        EVALUATION: accuracy, macro F1, annotator agreement; writes
        Task 6/Output/gpac_manual_scored.tsv and gpac_manual_results.json
"""
import argparse, csv, json, random, re, sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = HERE / "Output"
sys.path.insert(0, str(ROOT / "Task 4"))      # tagger.py also adds Task 2 and Task 3
from tagger import Tagger                      # noqa: E402
from tokenizer import tokenize                 # noqa: E402

ETHIOPIC = re.compile(r"[\u1200-\u137F]")
SEED, N_SENT, N_MANUAL = 42, 500, 30           # change N_SENT / N_MANUAL via options


def good_line(line, lo=5, hi=40):
    if len(line) > 1500:                      # far too long to be one sentence
        return False
    n_words = len(line.split())
    if not lo <= n_words <= hi:
        return False
    n_chars = n_eth = 0
    for c in line:
        if not c.isspace():
            n_chars += 1
            n_eth += bool(ETHIOPIC.match(c))
    return n_chars > 0 and n_eth / n_chars >= 0.8


SPLIT = re.compile(r"(?<=[።!?፧])\s+|\n+")


def sentence_stream(path, max_mb=0):
    """Read the file in 1 MB blocks and yield sentence-sized pieces.
    Works even if the file has gigantic lines or no line breaks at all."""
    buf, read = "", 0
    with open(path, encoding="utf-8", errors="ignore") as f:
        while True:
            block = f.read(1 << 20)
            if not block:
                break
            read += len(block)
            parts = SPLIT.split(buf + block)
            buf = parts.pop()
            if len(buf) > 200000:             # a block with no sentence end: drop it
                buf = ""
            yield from parts
            if max_mb and read >= max_mb * 1_000_000:
                return
    if buf:
        yield buf


def reservoir(path, k, rng, max_mb=0):
    """k random sentences that pass the filter, one pass over the file.
    max_mb > 0 reads only roughly the first max_mb million characters (faster)."""
    keep, seen, n = [], 0, 0
    for line in sentence_stream(path, max_mb):
        n += 1
        if n % 200000 == 0:
            print(f"  scanned {n:,} pieces, {seen:,} usable so far...", flush=True)
        line = line.replace("\ufeff", "").strip()
        if not good_line(line):
            continue
        seen += 1
        if len(keep) < k:
            keep.append(line)
        else:
            j = rng.randrange(seen)
            if j < k:
                keep[j] = line
    return keep, seen


def prepare(a):
    rng = random.Random(SEED)
    print("Reading GPAC (this can take a few minutes)...", flush=True)
    lines, eligible = reservoir(a.gpac, a.n * 4, rng, a.max_mb)
    tagger = Tagger()
    sents, seen_text = [], set()
    for line in lines:
        for toks in tokenize(line, tagger.lexicon):      # same rules as Task 1 / Task 4
            key = " ".join(toks)
            if 4 <= len(toks) <= 40 and key not in seen_text:
                seen_text.add(key)
                sents.append(toks)
    rng.shuffle(sents)
    sents = sents[: a.n]
    OUT.mkdir(exist_ok=True)

    tagged, unk_tokens, total = [], Counter(), 0
    with open(OUT / "gpac_sentences.tsv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow(["Sentence ID", "Sentence (tokens joined by a space)"])
        for i, toks in enumerate(sents, 1):
            w.writerow([i, " ".join(toks)])
    with open(OUT / "gpac_tagged.tsv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow(["Sentence ID", "Word", "Predicted tag"])
        for i, toks in enumerate(sents, 1):
            rows, _ = tagger.tag_tokens(toks)
            for word, tag, known, _sym in rows:
                w.writerow([i, word, tag])
                total += 1
                if not known:
                    unk_tokens[word] += 1
                tagged.append((i, word, tag, known))
    n_unk = sum(unk_tokens.values())
    stats = {"sentences": len(sents), "tokens": total, "unknown_tokens": n_unk,
             "unknown_share": round(n_unk / total, 4), "unknown_types": len(unk_tokens),
             "eligible_sentences_seen": eligible, "seed": SEED,
             "most_common_unknown": unk_tokens.most_common(30)}
    (OUT / "gpac_unknown_stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")

    manual_ids = sorted(random.Random(SEED).sample(range(1, len(sents) + 1), min(a.manual, len(sents))))
    with open(OUT / "gpac_manual_template.tsv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow(["sentence_id", "position", "word", "gold_annotator1", "gold_annotator2", "gold_final"])
        for i in manual_ids:
            for p, word in enumerate(sents[i - 1], 1):
                w.writerow([i, p, word, "", "", ""])
    print(f"{len(sents)} sentences, {total} tokens, unknown share {stats['unknown_share']:.1%}")
    print(f"manual sample: {len(manual_ids)} sentences -> Output/gpac_manual_template.tsv")


def score(a):
    from sklearn.metrics import accuracy_score, f1_score, cohen_kappa_score
    pred = {}
    with open(OUT / "gpac_tagged.tsv", encoding="utf-8") as f:
        pos = Counter()
        for r in csv.DictReader(f, delimiter="\t"):
            sid = int(r["Sentence ID"]); pos[sid] += 1
            pred[(sid, pos[sid])] = (r["Word"], r["Predicted tag"])
    rows = list(csv.DictReader(open(OUT / "gpac_manual_template.tsv", encoding="utf-8"), delimiter="\t"))
    if any(not r["gold_final"].strip() for r in rows):
        sys.exit("gold_final is empty for some tokens: finish the manual tagging first.")
    gold, hyp, kept, skipped = [], [], [], []
    for r in rows:
        word, p = pred[(int(r["sentence_id"]), int(r["position"]))]
        assert word == r["word"], f"token mismatch in sentence {r['sentence_id']}"
        if r["gold_final"].strip().upper() == "SKIP":      # glued tokens such as ይረሳል።ቃልን
            skipped.append(r); continue
        gold.append(r["gold_final"].strip()); hyp.append(p); kept.append(r)
    rows_all, rows = rows, kept
    res = {"sentences": len({r["sentence_id"] for r in rows_all}), "tokens": len(gold),
           "tokens_skipped_tokenisation_errors": len(skipped),
           "skipped_examples": [r["word"] for r in skipped[:10]],
           "accuracy": round(accuracy_score(gold, hyp), 4),
           "macro_f1": round(f1_score(gold, hyp, average="macro", zero_division=0), 4),
           "weighted_f1": round(f1_score(gold, hyp, average="weighted", zero_division=0), 4),
           "note": "macro F1 averages over tags present in gold or predictions of this small sample"}
    both = [(r["gold_annotator1"].strip(), r["gold_annotator2"].strip()) for r in rows
            if r["gold_annotator1"].strip() and r["gold_annotator2"].strip()
            and "SKIP" not in (r["gold_annotator1"].strip().upper(), r["gold_annotator2"].strip().upper())]
    if both:
        a1, a2 = zip(*both)
        res["annotator_agreement"] = round(sum(x == y for x, y in both) / len(both), 4)
        res["cohens_kappa"] = round(cohen_kappa_score(a1, a2), 4)
    with open(OUT / "gpac_manual_scored.tsv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow(["sentence_id", "position", "word", "gold", "predicted", "correct"])
        for r, g, h in zip(rows, gold, hyp):
            w.writerow([r["sentence_id"], r["position"], r["word"], g, h, int(g == h)])
    (OUT / "gpac_manual_results.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare"); p.add_argument("--gpac", required=True)
    p.add_argument("--n", type=int, default=N_SENT); p.add_argument("--max-mb", type=int, default=0, help="read only the first N million characters (0 = whole file)"); p.add_argument("--manual", type=int, default=N_MANUAL)
    sub.add_parser("score")
    a = ap.parse_args()
    prepare(a) if a.cmd == "prepare" else score(a)
