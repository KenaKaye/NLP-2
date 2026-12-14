"""Retrain the Amharic POS tagger from the raw WIC corpus and rebuild every output.

Run from anywhere:  python run_all.py

Runs Tasks 1 to 7 in order and stops at the first step that fails. Takes about
two minutes. All random seeds are fixed, so a rerun gives the same numbers.
Task 6 rescores the saved GPAC sample; re-sampling needs the raw GPAC corpus
(see README.md).
"""
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent

STEPS = [
    ("Task 1: preprocess WIC and split it", ["Task 1/preprocess.py"]),
    ("Task 2: estimate pi, A and B; tune alpha and k", ["Task 2/hmm_parameters.py"]),
    ("Task 3: Viterbi examples, worked trace, underflow demo", ["Task 3/viterbi.py"]),
    ("Task 4: build the merge lexicon for the tokeniser", ["Task 4/tokenizer.py"]),
    ("Task 4: tag the demo sentences", ["Task 4/tagger.py", "--demo"]),
    ("Task 5: evaluate on the WIC test set", ["Task 5/evaluate.py"]),
    ("Task 6: score the manually tagged GPAC sample", ["Task 6/gpac_pipeline.py", "score"]),
    ("Task 7: error analysis", ["Task 7/error_analysis.py"]),
]


def main():
    start = time.time()
    for number, (title, args) in enumerate(STEPS, 1):
        print(f"\n=== [{number}/{len(STEPS)}] {title}", flush=True)
        result = subprocess.run([sys.executable, *args], cwd=ROOT)
        if result.returncode != 0:
            sys.exit(f"\nStopped: step {number} failed ({' '.join(args)}).")
    print(f"\nDone in {time.time() - start:.0f} s. Outputs are in each task's Output folder.")


if __name__ == "__main__":
    main()
