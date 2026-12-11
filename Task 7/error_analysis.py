"""Task 7: error analysis of the HMM tagger on the WIC test set and on GPAC.

Run from the repository root (the folder that contains "Task 1" ... "Task 6"):

    python "Task 7/error_analysis.py"

Needs the outputs of earlier tasks (nothing is retrained, nothing is re-decoded):
    Task 1/Output/train.tsv                  training tokens (tag counts per word)
    Task 2/Output/tuning_results.csv         alpha / k results on validation
    Task 2/Output/hmm_meta.json              vocabulary size, unknown-word classes
    Task 5/Output/test_predictions.tsv       gold + HMM tag for every WIC test token
    Task 6/Output/gpac_manual_scored.tsv     gold + HMM tag for the manual GPAC sample
    Task 6/Output/gpac_tagged.tsv            (optional) all 500 tagged GPAC sentences
    Task 6/Output/gpac_sentences.tsv         (optional) sentence text of the GPAC sample

Writes to Task 7/Output:
    error_cases.tsv            the analysed errors: sentence, gold, predicted, facts, cause
    wic_error_summary.json     WIC test: where the errors are (unknown words, rare tags, ...)
    gpac_error_summary.json    GPAC sample: the same, plus accuracy for known vs unknown words
    gpac_errors.tsv            every wrongly tagged GPAC token with flags
    smoothing_mass.csv         share of each tag's emission mass that comes from smoothing
    gpac_spelling_rescue.json  how many unknown GPAC tokens a spelling/punctuation fix would make known
The written analysis is Task 7/task7_report.md; its numbers come from these files.
"""
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = HERE / "Output"
sys.path.insert(0, str(ROOT / "Task 4"))      # tagger.py also adds Task 2 and Task 3
from tagger import Tagger                      # noqa: E402

RARE_TAGS = {"PRONC", "PRONPC", "NUMC", "NUMPC", "PREPC", "ADJPC", "VC", "VPC",
             "ADJC", "INT", "UNC"}             # tags with < 0.5% of the training tokens

# The errors discussed in the report: (source, sentence_id, position, cause).
# Everything else about them (sentence, tags, unknown or not, training counts)
# is read from the data, not typed here.
CASES = [
    ("WIC",  104, 6,  "1 ambiguous word (title or noun, depends on context)"),
    ("WIC",  362, 10, "1 ambiguous word / inconsistent gold label (copula or verb)"),
    ("WIC",  147, 2,  "5 first-order limit (VP or VREL depends on the clause)"),
    ("WIC",  9,   5,  "2 unknown word (verb form never seen)"),
    ("WIC",  34,  2,  "2 unknown word with prefix and suffix (class sees only first and last letter)"),
    ("WIC",  100, 1,  "4 rare tag (PRONPC)"),
    ("WIC",  56,  7,  "6 tokenisation (quotation mark attached to the word in WIC)"),
    ("GPAC", 14,  1,  "3 domain shift (first-person pronoun, not in news text)"),
    ("GPAC", 333, 2,  "3/6 spelling variant (ዓ for አ) not normalised"),
    ("GPAC", 141, 21, "3/6 spelling variant (ሠ for ሰ) not normalised"),
    ("GPAC", 45,  27, "6 tokenisation (question mark attached to the word)"),
    ("GPAC", 367, 2,  "4 rare tag (PRONC)"),
    ("GPAC", 14,  5,  "6 tokenisation (the old full stop is split into two tokens)"),
]


# ------------------------------------------------------------------ helpers

def read_tsv(path):
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def load_train_counts():
    """word -> Counter of tags, and tag -> count, from the training split."""
    by_word, by_tag = defaultdict(Counter), Counter()
    with open(ROOT / "Task 1" / "Output" / "train.tsv", encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            by_word[r["word"]][r["tag"]] += 1
            by_tag[r["tag"]] += 1
    return by_word, by_tag


def normalise_spelling(word):
    """Map Ethiopic letter variants that sound the same onto the form WIC mostly uses.

    ሐ ኀ -> ሀ, ሠ -> ሰ, ጸ <- ፀ, ዐ -> አ (all seven orders, same order for order);
    ዓ (the 4th order) is written አ in WIC (ዓመት -> አመት).
    Used here only to MEASURE how many unknown tokens are spelling variants; the
    tagger itself is not changed.
    """
    out = []
    for ch in word:
        c = ord(ch)
        if 0x1210 <= c <= 0x1217:      # ሐ family -> ሀ family
            c -= 0x10
        elif 0x1280 <= c <= 0x1287:    # ኀ family -> ሀ family
            c -= 0x80
        elif 0x1220 <= c <= 0x1227:    # ሠ family -> ሰ family
            c += 0x10
        elif 0x1340 <= c <= 0x1347:    # ፀ family -> ጸ family
            c -= 0x8
        elif ch == "ዓ":                # ዓ -> አ
            c = 0x12A0
        elif 0x12D0 <= c <= 0x12D6:    # ዐ family -> አ family
            c -= 0x30
        out.append(chr(c))
    return "".join(out)


def top(counter, n=10):
    return [[list(k) if isinstance(k, tuple) else k, v] for k, v in counter.most_common(n)]


# ---------------------------------------------------------------- WIC part

def wic_part(tagger, by_word, by_tag):
    rows = read_tsv(ROOT / "Task 5" / "Output" / "test_predictions.tsv")
    sent = defaultdict(list)
    for r in rows:
        sent[int(r["sentence_id"])].append(r)
    err = [r for r in rows if r["gold"] != r["hmm"]]
    unk = [r for r in rows if r["in_V"] == "0"]
    unk_err = [r for r in err if r["in_V"] == "0"]
    rare = [r for r in rows if r["gold"] in RARE_TAGS]
    rare_err = [r for r in rare if r["gold"] != r["hmm"]]
    glued_quote = [r for r in rows if '"' in r["word"] and r["word"] != '"']
    copula = [r for r in rows if r["word"] == "ነው"]
    summary = {
        "tokens": len(rows), "errors": len(err),
        "accuracy": round(1 - len(err) / len(rows), 4),
        "unknown_tokens": len(unk), "unknown_share_of_tokens": round(len(unk) / len(rows), 4),
        "errors_on_unknown_words": len(unk_err),
        "unknown_share_of_errors": round(len(unk_err) / len(err), 4),
        "unknown_word_accuracy": round(1 - len(unk_err) / len(unk), 4),
        "rare_tag_tokens": len(rare), "rare_tag_errors": len(rare_err),
        "rare_tag_accuracy": round(1 - len(rare_err) / len(rare), 4),
        "rare_tag_share_of_tokens": round(len(rare) / len(rows), 4),
        "tokens_with_quote_attached": len(glued_quote),
        "quote_attached_errors": sum(r["gold"] != r["hmm"] for r in glued_quote),
        "word_ነው_gold_counts": dict(Counter(r["gold"] for r in copula)),
        "word_ነው_hmm_counts": dict(Counter(r["hmm"] for r in copula)),
        "top_confusions_all": top(Counter((r["gold"], r["hmm"]) for r in err), 10),
        "top_confusions_unknown_words": top(Counter((r["gold"], r["hmm"]) for r in unk_err), 10),
        "top_gold_tags_wrong_on_ADJ_to_N": top(Counter(r["word"] for r in err
                                                       if r["gold"] == "ADJ" and r["hmm"] == "N"), 8),
    }
    (OUT / "wic_error_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary, sent


# --------------------------------------------------------------- GPAC part

def gpac_part(tagger):
    path = ROOT / "Task 6" / "Output" / "gpac_manual_scored.tsv"
    rows = read_tsv(path)
    sent = defaultdict(list)
    for r in rows:
        sent[int(r["sentence_id"])].append(r)
    full = {}
    sp = ROOT / "Task 6" / "Output" / "gpac_sentences.tsv"
    if sp.exists():                                     # the full sentence, incl. skipped tokens
        for r in read_tsv(sp):
            full[int(r["Sentence ID"])] = r["Sentence (tokens joined by a space)"]
    for r in rows:
        r["known"] = tagger.lookup.is_known(r["word"])
        r["correct"] = int(r["correct"])
    err = [r for r in rows if not r["correct"]]
    kn = [r for r in rows if r["known"]]
    un = [r for r in rows if not r["known"]]
    acc = lambda xs: round(sum(r["correct"] for r in xs) / len(xs), 4) if xs else None
    qmark = [r for r in err if r["word"].endswith("?")]
    variant = [r for r in err if not r["known"] and normalise_spelling(r["word"]) != r["word"]
               and tagger.lookup.is_known(normalise_spelling(r["word"].rstrip("?")))]
    summary = {
        "tokens": len(rows), "errors": len(err), "accuracy": acc(rows),
        "known_tokens": len(kn), "known_accuracy": acc(kn),
        "unknown_tokens": len(un), "unknown_share_of_tokens": round(len(un) / len(rows), 4),
        "unknown_accuracy": acc(un),
        "errors_on_unknown_words": sum(not r["known"] for r in err),
        "unknown_share_of_errors": round(sum(not r["known"] for r in err) / len(err), 4),
        "errors_on_words_ending_in_question_mark": len(qmark),
        "errors_that_are_unknown_spelling_variants": len(variant),
        "spelling_variant_examples": [r["word"] for r in variant][:10],
        "top_confusions": top(Counter((r["gold"], r["predicted"]) for r in err), 10),
        "top_confusions_by_gold_tag": top(Counter(r["gold"] for r in err), 8),
    }
    (OUT / "gpac_error_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    with open(OUT / "gpac_errors.tsv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow(["sentence_id", "position", "word", "gold", "predicted", "unknown_word",
                    "ends_in_question_mark", "spelling_variant_of_known_word"])
        for r in err:
            w.writerow([r["sentence_id"], r["position"], r["word"], r["gold"], r["predicted"],
                        int(not r["known"]), int(r["word"].endswith("?")),
                        int(r in variant)])
    return summary, sent, full


def spelling_rescue(tagger):
    """How many unknown GPAC tokens become known after a spelling / '?' fix (measurement only)."""
    path = ROOT / "Task 6" / "Output" / "gpac_tagged.tsv"
    if not path.exists():
        print("  (gpac_tagged.tsv not found: spelling-rescue estimate skipped)")
        return None
    unk = Counter()
    total = 0
    for r in read_tsv(path):
        total += 1
        if not tagger.lookup.is_known(r["Word"]):
            unk[r["Word"]] += 1
    n_unk = sum(unk.values())
    fixed_q = fixed_sp = fixed_both = 0
    for w, c in unk.items():
        wq = w.rstrip("?")
        ws = normalise_spelling(w)
        wb = normalise_spelling(wq)
        fixed_q += c * (wq != w and tagger.lookup.is_known(wq))
        fixed_sp += c * (ws != w and tagger.lookup.is_known(ws))
        fixed_both += c * (wb != w and tagger.lookup.is_known(wb))
    res = {"tokens": total, "unknown_tokens": n_unk, "unknown_share": round(n_unk / total, 4),
           "made_known_by_removing_trailing_question_mark": fixed_q,
           "made_known_by_spelling_normalisation": fixed_sp,
           "made_known_by_either_fix": fixed_both,
           "unknown_share_after_either_fix": round((n_unk - fixed_both) / total, 4)}
    (OUT / "gpac_spelling_rescue.json").write_text(
        json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    return res


# ---------------------------------------------------------------- smoothing

def smoothing_table(by_tag):
    """Share of each tag's emission probability mass that smoothing hands to words
    the tag never emitted: alpha*|cols| / (C(t) + alpha*|cols|)."""
    meta = json.loads((ROOT / "Task 2" / "Output" / "hmm_meta.json").read_text(encoding="utf-8"))
    cols = len(meta["known_words"]) + len(meta["unk_classes"])
    alphas = [1.0, 0.1, 0.01]
    with open(OUT / "smoothing_mass.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["tag", "train_tokens"] + [f"smoothing_share_alpha_{a}" for a in alphas])
        for t in sorted(by_tag, key=by_tag.get, reverse=True):
            w.writerow([t, by_tag[t]] + [round(a * cols / (by_tag[t] + a * cols), 3) for a in alphas])
    tune = [r for r in read_tsv_csv(ROOT / "Task 2" / "Output" / "tuning_results.csv")
            if r["unk_mode"] == "classes" and r["k"] == "1"]
    return {r["alpha"]: round(float(r["accuracy"]), 4) for r in tune}, cols


def read_tsv_csv(path):
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


# --------------------------------------------------------------------- main

def main():
    OUT.mkdir(exist_ok=True)
    tagger = Tagger()
    by_word, by_tag = load_train_counts()
    wic_sum, wic_sent = wic_part(tagger, by_word, by_tag)
    gp_sum, gp_sent, gp_full = gpac_part(tagger)
    rescue = spelling_rescue(tagger)
    alpha_acc, cols = smoothing_table(by_tag)

    with open(OUT / "error_cases.tsv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow(["source", "sentence_id", "position", "word", "gold", "predicted",
                    "unknown_word", "unk_class_used", "train_tag_counts_of_word", "cause", "sentence"])
        for src, sid, pos, cause in CASES:
            pool = wic_sent if src == "WIC" else gp_sent
            toks = pool.get(sid, [])
            hit = [r for r in toks if int(r["position"]) == pos]
            if not hit:
                print(f"  case {src} {sid}/{pos} not found: skipped")
                continue
            r = hit[0]
            pred = r["hmm"] if src == "WIC" else r["predicted"]
            text = " ".join(t["word"] for t in toks)
            if src == "GPAC" and sid in gp_full:
                text = gp_full[sid]
            counts = dict(by_word.get(r["word"], {}))
            w.writerow([src, sid, pos, r["word"], r["gold"], pred,
                        int(not tagger.lookup.is_known(r["word"])), tagger.lookup.symbol(r["word"]),
                        json.dumps(counts, ensure_ascii=False) if counts else "never seen", cause, text])

    print(f"WIC test: {wic_sum['errors']} errors, {wic_sum['unknown_share_of_errors']:.1%} on unknown words "
          f"({wic_sum['unknown_share_of_tokens']:.1%} of tokens); rare-tag accuracy {wic_sum['rare_tag_accuracy']:.1%}")
    print(f"GPAC sample: {gp_sum['errors']} errors, {gp_sum['unknown_share_of_errors']:.1%} on unknown words; "
          f"known acc {gp_sum['known_accuracy']}, unknown acc {gp_sum['unknown_accuracy']}")
    if rescue:
        print(f"GPAC unknown share {rescue['unknown_share']:.1%} -> {rescue['unknown_share_after_either_fix']:.1%} "
              f"after spelling and '?' fixes")
    print("validation accuracy by alpha (classes, k=1):", alpha_acc)
    print(f"files written to {OUT}")


if __name__ == "__main__":
    main()
