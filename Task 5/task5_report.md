# Task 5: evaluation on the WIC test set

Produced by `python "Task 5/evaluate.py"`. Every number below is computed by that script.

## Setup

- **Model:** the saved Task 2 HMM (α = 0.01, k = 1, unknown-word mode `classes`), decoded with the Task 3 Viterbi code. Nothing is retrained.
- **Data:** WIC test split from Task 1: 20,526 tokens. The gold WIC tokens are decoded sentence by sentence. The Task 4 tokeniser is not used, so the tokens line up one to one with the gold tags.
- **Test-set use:** α, k and the Task 4 lexicon were all chosen on validation. The test set was used only for this evaluation.
- **Wiring check:** before reading the test set, the script re-scores validation. It gets 85.33% (18,104 of 21,217), which matches Task 2's reported value.
- **Known vs unknown:** a word is *known* if it is in the HMM vocabulary V, meaning it was seen more than k = 1 times in training (the words `lookup.is_known` accepts). Words seen once in training were replaced by `<UNK>` classes during training, so the HMM treats them as unknown too. The baseline knows every training word, so both splits are shown.
- **Macro F1** averages the per-tag F1 over every tag that occurs in the gold or the predicted test tags. **Weighted F1** weights each tag's F1 by its number of gold test tokens.

## Results

### HMM against the most-frequent-tag baseline

| System | Accuracy | Macro F1 | Weighted F1 |
|---|---|---|---|
| HMM (Viterbi) | 85.92% | 0.5944 | 0.8568 |
| Baseline (unseen word → N) | 81.77% | 0.5815 | 0.8099 |
| Difference (HMM − baseline) | +4.15 pts | +0.0129 | +0.0468 |

### Accuracy for known and unknown words

| Word group | Tokens | Share | HMM accuracy | Baseline accuracy |
|---|---|---|---|---|
| All | 20,526 | 100% | 85.92% | 81.77% |
| Known (in V, train count > 1) | 16,746 | 81.58% | 90.43% | 90.97% |
| Unknown (not in V → `<UNK>` class) | 3,780 | 18.42% | 65.95% | 41.01% |
| Seen in training (any count) | 17,826 | 86.85% | 88.91% | 90.18% |
| Never seen in training | 2,700 | 13.15% | 66.19% | 26.22% |
| Seen exactly once (unknown to the HMM, known to the baseline) | 1,080 | 5.26% | 65.37% | 77.96% |

### Precision, recall and F1 per tag (HMM)

Sorted by test support. The last column gives the baseline's F1 for comparison. Macro F1 covers 30 tags. Tags absent from the test set: INT.

| Tag | Support | Precision | Recall | F1 | Baseline F1 |
|---|---|---|---|---|---|
| N | 7410 | 0.932 | 0.934 | 0.933 | 0.849 |
| NP | 3322 | 0.824 | 0.874 | 0.848 | 0.820 |
| VP | 1533 | 0.701 | 0.685 | 0.693 | 0.655 |
| PUNC | 1379 | 0.997 | 0.996 | 0.996 | 0.997 |
| V | 1293 | 0.889 | 0.817 | 0.851 | 0.847 |
| ADJ | 941 | 0.869 | 0.741 | 0.800 | 0.803 |
| VREL | 826 | 0.706 | 0.754 | 0.729 | 0.695 |
| NUMCR | 587 | 0.895 | 0.963 | 0.928 | 0.857 |
| PREP | 547 | 0.853 | 0.956 | 0.902 | 0.901 |
| VN | 539 | 0.789 | 0.848 | 0.818 | 0.812 |
| NC | 453 | 0.817 | 0.786 | 0.801 | 0.730 |
| NUMP | 249 | 0.918 | 0.944 | 0.931 | 0.784 |
| ADJP | 238 | 0.537 | 0.366 | 0.435 | 0.429 |
| ADV | 230 | 0.648 | 0.591 | 0.618 | 0.655 |
| NPC | 226 | 0.637 | 0.863 | 0.733 | 0.539 |
| CONJ | 150 | 0.874 | 0.787 | 0.828 | 0.847 |
| PRONP | 148 | 0.684 | 0.791 | 0.734 | 0.734 |
| PRON | 119 | 0.744 | 0.563 | 0.641 | 0.660 |
| VPC | 106 | 0.567 | 0.358 | 0.439 | 0.230 |
| AUX | 92 | 0.680 | 0.761 | 0.718 | 0.800 |
| NUMOR | 30 | 1.000 | 0.833 | 0.909 | 0.929 |
| VC | 28 | 0.500 | 0.214 | 0.300 | 0.318 |
| ADJC | 22 | 0.692 | 0.409 | 0.514 | 0.632 |
| UNC | 15 | 0.385 | 0.333 | 0.357 | 0.000 |
| PRONPC | 13 | 0.000 | 0.000 | 0.000 | 0.000 |
| ADJPC | 11 | 0.600 | 0.273 | 0.375 | 0.308 |
| PRONC | 8 | 0.000 | 0.000 | 0.000 | 0.364 |
| NUMC | 7 | 0.000 | 0.000 | 0.000 | 0.250 |
| NUMPC | 3 | 0.000 | 0.000 | 0.000 | 0.000 |
| PREPC | 1 | 0.000 | 0.000 | 0.000 | 0.000 |

Full table: `Output/per_tag_metrics.csv`.

### Confusion matrix

Rows are gold tags and columns are predicted tags. Each row is divided by its gold count, so the diagonal is the recall. Rows for tags absent from the test set are left out of the picture.

![Row-normalised confusion matrix](Output/confusion_matrix.png)

Files: `Output/confusion_row_normalised.csv` (row-normalised) and `Output/confusion_counts.csv` (raw counts).

**Five most frequent confusions** (2,890 HMM errors in total):

| # | Gold tag | Predicted tag | Tokens | Share of gold tag | Share of all errors |
|---|---|---|---|---|---|
| 1 | VP | NP | 214 | 13.96% | 7.40% |
| 2 | ADJ | N | 148 | 15.73% | 5.12% |
| 3 | VP | VREL | 144 | 9.39% | 4.98% |
| 4 | NP | VP | 137 | 4.12% | 4.74% |
| 5 | ADJP | NP | 113 | 47.48% | 3.91% |

## Interpretation

**What the transition model adds.** The HMM beats the most-frequent-tag baseline by +4.15 accuracy points and +0.0129 macro F1. The whole gain comes from words never seen in training: the HMM tags 66.2% of them correctly, the baseline 26.2%. The baseline gives every unseen word the same tag (N). The HMM chooses from the previous tag, the transition to the next word, and the word's `<UNK>` class (its first and last letter, or a digit). On known words the baseline is slightly ahead (90.4% against 91.0%). The word's own most frequent tag is already a strong guess there. The transitions fix some ambiguous words, but they overrule a correct lexical choice a little more often.

**A cost of k = 1.** 1,080 test tokens are words seen exactly once in training. Task 2 chose k = 1 on validation, so the HMM has no emission for these words and treats them as unknown (65.4% correct). The baseline still knows their one training tag and gets 78.0%. This is why the baseline is slightly ahead on all words seen in training. A useful extension would keep each word's own emission even when it is rare, and use the `<UNK>` classes only for words never seen.

**Known against unknown words.** Known words reach 90.4% accuracy and unknown words only 66.0%. Unknown words make up 18.4% of the test tokens. Amharic attaches prepositions, conjunctions, articles and person markers to the word, so many test word forms never occur in training, even when their stem does. The `<UNK>` classes only look at the first and last letter. That catches common prefixes such as በ-/ለ-/የ- (prepositional NP, ADJP and similar tags) but not the rest of the word.

**Best tags** (F1, tags with at least 20 test tokens): PUNC (1.00), N (0.93), NUMP (0.93), NUMCR (0.93), NUMOR (0.91). PUNC is almost a closed list (። ፣ ፤ " /). N is the largest class, and the HMM's default for unknown words. The number tags have a clear surface marker: digits, and for NUMP a prepositional prefix on the digits (በ2010), which the `<UNK:በ+digit>` class captures.

**Worst tags:** VC (0.30, 28 tokens), ADJP (0.43, 238 tokens), VPC (0.44, 106 tokens), ADJC (0.51, 22 tokens), ADV (0.62, 230 tokens). The weak tags are mostly the compound tags ending in C (word + attached conjunction) and P (word + attached preposition), and the rarer open-class tags. Three things combine. (1) These tags are rare in training, so their emission rows are learnt from few examples and smoothing takes a larger share of them. (2) The affix that sets them apart, such as -ና "and" or a prepositional prefix, is inside the word. The HMM sees whole word forms, and the `<UNK>` classes only look at the first and last letter. (3) Many of these forms are unknown words, and those fall back on the class and transition statistics, which favour the frequent tags N, V and NP. Tags with fewer than 20 test tokens are too rare to rank reliably: ADJPC (11), NUMC (7), NUMPC (3), PREPC (1), PRONC (8), PRONPC (13), UNC (15).

**Confusions** (read from `Output/test_predictions.tsv`):

- **VP → NP** and **NP → VP.** Both tags mark a word with a prepositional prefix (በ-, ለ-, ከ-, የ-), on a verb or on a noun. Over half of the VP → NP errors are unknown words. Their `<UNK>` class, for example `<UNK:በ_ው>`, records the prefix but cannot tell a verb stem from a noun stem, so the more frequent NP wins.
- **VP → VREL.** These are mostly forms starting with የ- or ያ- (የሚገኙ, የቻለው). Both tags mark such forms in WIC, depending on the clause they head. The difference depends on context beyond the previous tag, which a first-order HMM cannot see.
- **ADJ → N.** These are often titles such as ፕሬዚዳንት and ሚኒስትር, which WIC tags ADJ when they come before a name. The same words are tagged N elsewhere, and the previous tag alone does not show which use it is.
- **ADJP → NP.** About half of all ADJP tokens are tagged NP. Both carry the same prefixes, and NP is far more frequent, so its transitions and emissions dominate whenever the word is unknown or ambiguous.

All five confusions come from the same two limits: whole-word emissions that cannot see the morphology inside the word, and a one-tag history. Task 7 analyses individual examples.


Test-set predictions for both systems are saved in `Output/test_predictions.tsv`, for the error analysis in Task 7.
