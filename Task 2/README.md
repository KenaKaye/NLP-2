# Task 2: how to run and use the parameters

From this folder:

```
pip install -r requirements.txt
python hmm_parameters.py
```

It takes about a minute, reads `../Task 1/Output/train.tsv` and `validation.tsv`, and rewrites `Output/`. Explanations and results are in `task2_report.md`. To train the basic version with one `<UNK>` into another folder, run `python hmm_parameters.py --single-unk --out Output_single`.

## For Tasks 3 to 6: loading the model

Run from the repository root:

```python
import sys
sys.path.insert(0, "Task 2")
import numpy as np
from word_lookup import load_model

pi, A, B, tags, lookup = load_model()
log_pi, log_A, log_B = np.log(pi), np.log(A), np.log(B)

sentence = ["በ2019", "ተመራማሪዎችና", "።"]
obs = [lookup.index(w) for w in sentence]      # columns of B, the input to Viterbi
for w in sentence:
    print(w, lookup.is_known(w), lookup.symbol(w))
```

- **Always use `lookup`.** Unknown words are split into classes by first letter, last letter and digits. Your own `<UNK>` mapping would give wrong results.
- `lookup.is_known(w)` is False for unknown words. Use it to mark `<UNK>` words in the tool (Task 4), to split known and unknown accuracy (Task 5) and to get the unknown share for GPAC (Task 6).
- `A[i, j]` is P(tags[j] | tags[i]): previous tag in the row, current tag in the column.
- `B[i, j]` is P(symbol j | tags[i]).
- The values are already smoothed, so no log is −∞.
- Check for the Task 3 decoder: it should score 85.33% (18,104 of 21,217 tokens) on `validation.tsv`.

Read the Task 1 TSV files with a CSV parser, for example `pandas.read_csv(path, sep="\t", keep_default_na=False)`. Splitting lines on tabs leaves the `"` tokens wrongly quoted.
