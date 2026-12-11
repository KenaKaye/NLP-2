"""Task 4: Amharic POS tagger (command line, with an optional window).

Loads the saved Task 2 HMM and the Task 4 merge lexicon (no retraining),
tokenises raw Amharic text with the shared Task 1 rules, decodes every
sentence with the Task 3 Viterbi decoder, and prints each word with its tag.
Words outside the training vocabulary are marked <UNK>.

Run from the repository root:
    python "Task 4/tagger.py" "ተማሪዎቹ ወደ ትምህርት ቤት ሄዱ።"   tag one text
    python "Task 4/tagger.py" --file input.txt                  tag a UTF-8 file
    python "Task 4/tagger.py"                                   type sentences, empty line quits
    python "Task 4/tagger.py" --gui                             open a window
    python "Task 4/tagger.py" --demo                            tag demo_sentences.txt and
                                                                write Output/demo_output.md
"""
import argparse
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "Task 2"))
sys.path.insert(0, str(ROOT / "Task 3"))
sys.path.insert(0, str(HERE))

from tokenizer import DATA, MergeLexicon, read_sentences, tokenize  # noqa: E402
from viterbi import viterbi  # noqa: E402  (Task 3 decoder)
from word_lookup import load_model  # noqa: E402  (Task 2 parameters)

DEMO_INPUT = HERE / "demo_sentences.txt"
DEMO_OUTPUT = HERE / "Output" / "demo_output.md"


class Tagger:
    """Saved HMM + lexicon, loaded once from disk."""

    def __init__(self):
        pi, A, B, self.tags, self.lookup = load_model()
        self.log_pi, self.log_A, self.log_B = np.log(pi), np.log(A), np.log(B)
        self.lexicon = MergeLexicon.load()

    def tag_tokens(self, tokens):
        """One tokenised sentence -> list of (word, tag, known, symbol)."""
        obs = [self.lookup.index(w) for w in tokens]
        path, score, _, _ = viterbi(obs, self.log_pi, self.log_A, self.log_B)
        rows = [(w, self.tags[t], self.lookup.is_known(w), self.lookup.symbol(w))
                for w, t in zip(tokens, path)]
        return rows, score

    def tag_text(self, text):
        """Raw text -> one (rows, log score) pair per sentence (rule R4).

        A byte-order mark (U+FEFF) is an encoding artefact, not text: Notepad
        and PowerShell pipes put one in front of the first word, which would
        then look unknown. It is removed before tokenising.
        """
        text = text.replace("﻿", "")
        return [self.tag_tokens(s) for s in tokenize(text, self.lexicon)]


def format_sentence(rows):
    width = max(len(w) for w, *_ in rows) + 2
    lines = []
    for word, tag, known, symbol in rows:
        mark = "" if known else f"<UNK>  (as {symbol})"
        lines.append(f"  {word:<{width}}{tag:<8}{mark}")
    return "\n".join(lines)


def print_text(tagger, text):
    results = tagger.tag_text(text)
    if not results:
        print("(no tokens)")
    for i, (rows, score) in enumerate(results, 1):
        unk = sum(not known for _, _, known, _ in rows)
        print(f"Sentence {i}: {len(rows)} tokens, {unk} <UNK>, log score {score:.2f}")
        print(format_sentence(rows))
        print()


# ---------------------------------------------------------------- demo

def run_demo(tagger, source=DEMO_INPUT, output=DEMO_OUTPUT):
    """Tag the demo sentences and check that none of them is a WIC sentence."""
    wic = {tuple(w for w, _ in s)
           for name in ("train", "validation", "test")
           for s in read_sentences(DATA / f"{name}.tsv")}
    texts = [line.strip() for line in source.read_text(encoding="utf-8").splitlines()
             if line.strip() and not line.startswith("#")]
    md = [
        "# Task 4: tagger demonstration on sentences not in WIC",
        "",
        "Produced by `python \"Task 4/tagger.py\" --demo` from "
        "`Task 4/demo_sentences.txt`. The sentences were written for this demo. "
        "Each tokenised sentence was compared with all 8,078 WIC sentences "
        "(train, validation and test); none matches.",
        "",
        "Words marked **<UNK>** are outside the training vocabulary; the "
        "column *HMM symbol* shows the unknown-word class they were mapped to.",
        "",
    ]
    total = unknown = 0
    for i, text in enumerate(texts, 1):
        results = tagger.tag_text(text)
        md += [f"## Input {i}", "", f"`{text}`", ""]
        for j, (rows, score) in enumerate(results, 1):
            tokens = tuple(w for w, *_ in rows)
            if tokens in wic:
                raise SystemExit(f"Demo input {i} is a WIC sentence: {text}")
            total += len(rows)
            unknown += sum(not k for _, _, k, _ in rows)
            if len(results) > 1:
                md += [f"Sentence {j}:", ""]
            md += ["| Word | Predicted tag | Vocabulary | HMM symbol |",
                   "| --- | --- | --- | --- |"]
            md += [f"| {w} | {t} | {'known' if k else '**<UNK>**'} | {s} |"
                   for w, t, k, s in rows]
            md += ["", f"Log score: `{score:.4f}`", ""]
    md += [f"**Totals:** {len(texts)} inputs, {total} tokens, {unknown} "
           f"unknown ({unknown / total:.1%}).", ""]
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(md), encoding="utf-8")
    print(f"Tagged {len(texts)} demo inputs ({total} tokens, {unknown} <UNK>); wrote {output}")


# ---------------------------------------------------------------- GUI

def run_gui(tagger):
    import tkinter as tk
    from tkinter import font, ttk

    root = tk.Tk()
    root.title("Amharic POS tagger (HMM + Viterbi)")
    families = set(font.families())
    family = next((f for f in ("Nyala", "Ebrima", "Abyssinica SIL", "Noto Sans Ethiopic")
                   if f in families), "TkDefaultFont")
    amharic = (family, 13)

    ttk.Label(root, text="Amharic text (sentences end with ። or !):").pack(anchor="w", padx=8, pady=(8, 2))
    entry = tk.Text(root, height=4, width=80, font=amharic, wrap="word")
    entry.pack(fill="x", padx=8)

    table = ttk.Treeview(root, columns=("sent", "word", "tag", "vocab"), show="headings", height=18)
    for col, title, width in [("sent", "Sentence", 70), ("word", "Word", 260),
                              ("tag", "Predicted tag", 110), ("vocab", "Vocabulary", 220)]:
        table.heading(col, text=title)
        table.column(col, width=width, anchor="w")
    ttk.Style().configure("Treeview", font=amharic, rowheight=28)
    table.tag_configure("unk", background="#fde2e2")
    status = ttk.Label(root, text="")

    def on_tag(_event=None):
        table.delete(*table.get_children())
        results = tagger.tag_text(entry.get("1.0", "end"))
        n = u = 0
        for i, (rows, _) in enumerate(results, 1):
            for word, tag, known, symbol in rows:
                vocab = "known" if known else f"<UNK> ({symbol})"
                table.insert("", "end", values=(i, word, tag, vocab), tags=() if known else ("unk",))
                n += 1
                u += not known
        status.config(text=f"{len(results)} sentences, {n} tokens, {u} <UNK> (highlighted)")
        return "break"

    ttk.Button(root, text="Tag  (Ctrl+Enter)", command=on_tag).pack(anchor="e", padx=8, pady=4)
    table.pack(fill="both", expand=True, padx=8)
    status.pack(anchor="w", padx=8, pady=(2, 8))
    entry.bind("<Control-Return>", on_tag)
    entry.focus_set()
    root.mainloop()


# ---------------------------------------------------------------- main

def main():
    for stream in (sys.stdout, sys.stdin):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(
        description="Tag Amharic text with the saved HMM (Task 4).",
        epilog="With no text, --file, --gui or --demo, reads one sentence per line; "
               "an empty line quits.")
    ap.add_argument("text", nargs="*", help="Amharic text to tag")
    ap.add_argument("--file", type=Path, help="tag a UTF-8 text file")
    ap.add_argument("--gui", action="store_true", help="open the tagger window")
    ap.add_argument("--demo", action="store_true",
                    help="tag demo_sentences.txt and write Output/demo_output.md")
    args = ap.parse_args()

    tagger = Tagger()
    if args.demo:
        run_demo(tagger)
    elif args.gui:
        run_gui(tagger)
    elif args.file:
        print_text(tagger, args.file.read_text(encoding="utf-8"))
    elif args.text:
        print_text(tagger, " ".join(args.text))
    else:
        print("Type an Amharic sentence and press Enter (empty line quits).")
        for line in sys.stdin:
            if not line.strip():
                break
            print_text(tagger, line)


if __name__ == "__main__":
    main()
