# Task 2: HMM parameter estimation

The tagger is a first-order HMM. The 31 WIC tags are the hidden states and the words are the observations. Its parameters are estimated by counting in the training set (6,417 sentences, 158,776 tokens). The smoothing value α and the rare-word threshold k are chosen on the validation set. The test set is not used.

## 1. Estimates

**Initial probabilities.** π(t) is the share of training sentences that start with tag t:

π(t) = C(sentences starting with t) / C(sentences)

NP starts 46.0% of sentences and N starts 20.0%. AUX and PREPC never start one. Full table: `Output/pi.csv`.

**Transition probabilities.** A(t′ → t) is how often tag t follows tag t′:

A(t′ → t) = C(t′, t) / C(t′, ·)

Pairs are counted only inside a sentence. C(t′, ·) leaves out sentence-final tokens, which have no successor. This gives 158,776 − 6,417 = 152,359 transitions. Only 623 of the 961 possible tag pairs occur. The matrix reflects Amharic word order: adjectives come before nouns (ADJ → N, 0.70), and verbs usually end the sentence (V → PUNC, 0.65). Rows for rare tags are unreliable: PREPC occurs 3 times in training and INT twice. Files: `Output/A.csv`, `Output/A_counts.csv`.

![Transition heatmap](Output/A_heatmap.png)

**Emission probabilities.** B(t, w) is how often tag t produces word w:

B(t, w) = C(t, w) / C(t)

| Tag | Most frequent words (count) |
|---|---|
| N | ማእከል (864), ብር (786), እንፎርሜሽን (533) |
| NP | ለዋልታ (358), የልማት (345), የኢትዮጵያ (336) |
| VP | እንደገለጹት (425), ሲሆን (164), እንደሆነ (110) |
| PUNC | ። (6,406), ፣ (2,871), ፤ (1,116) |
| V | አስታወቀ (456), ገልጸዋል (431), ዘግቧል (372) |

Up to ten words for every tag are in `Output/B_top_words.csv`. The full matrix is in `Output/B_full.csv`.

## 2. Unknown words

Training words seen k times or fewer are treated as unknown, so the model learns which tags rare words tend to have. With k = 1, the vocabulary V shrinks from 29,083 to 12,122 words, and 19.1% of validation tokens are unknown. With k = 2, V has 7,869 words and 22.8% are unknown.

**Basic version.** Every unknown word becomes `<UNK>`.

**Extension: unknown-word classes.** A single `<UNK>` hides the prefixes, suffixes and digits that often reveal an Amharic word's tag. The spec's optional extension is therefore used, and each unknown word goes to the first class below that exists:

1. Words containing a digit: first character plus "digit" (`<UNK:በ+digit>`) if the word does not start with a digit, then `<UNK:digit>`.
2. Other words: first and last character (`<UNK:መ_ና>`), then first character only (`<UNK:መ_>`).
3. Anything else: `<UNK>`.

The spec suggests digits, punctuation and suffixes. The first character is added because common Amharic prefixes, such as በ, የ, ለ and ከ, are a single character. Punctuation has no class of its own; it is covered by the first and last characters. A class exists only if at least 10 rare training tokens fit it. This limit was fixed in advance, not tuned. With k = 1 there are 367 unknown symbols, including `<UNK>`. Examples:

| Class | Training tokens | Most frequent tag |
|---|---|---|
| `<UNK:digit>` | 736 | NUMCR (92%) |
| `<UNK:በ+digit>` | 163 | NUMP (90%) |
| `<UNK:መ_ና>` | 171 | NC (82%) |
| `<UNK:በ_ና>` | 333 | NPC (67%) |

The full list is in `Output/unk_classes.csv`.

## 3. Smoothing

Without smoothing, an unseen event has probability 0 (log = −∞), which blocks every path through it. Add-α smoothing gives each event a small extra count. The same α is used for all three distributions:

- π(t) = (C(sentences starting with t) + α) / (C(sentences) + α|T|)
- A(t′ → t) = (C(t′, t) + α) / (C(t′, ·) + α|T|)
- B(t, w) = (C(t, w) + α) / (C(t) + α(|V| + U))

|T| = 31, and U is the number of unknown symbols. In the basic version U = 1, which is the spec's formula. With classes U = 367, so that each row of B still sums to 1.

## 4. Choosing the settings on validation

Token accuracy on the validation set (21,217 tokens):

| α | One `<UNK>`, k = 1 | One `<UNK>`, k = 2 | Classes, k = 1 | Classes, k = 2 |
|---|---|---|---|---|
| 1 | 75.95% | 75.16% | 82.19% | 83.00% |
| 0.1 | 78.72% | 77.03% | 85.16% | 84.94% |
| 0.01 | 78.90% | 77.18% | **85.33%** | 85.05% |
| 0.001 | 78.91% | 77.15% | 85.25% | 85.04% |
| 0.0001 | 78.91% | 77.16% | 85.23% | 85.03% |
| 0.00001 | 78.91% | 77.16% | 85.23% | 85.03% |

**Chosen: unknown-word classes, α = 0.01, k = 1.**

- **Classes** matter most. Accuracy on unknown words doubles, from 34.2% to 68.0%. Accuracy on known words stays at 89.4% to 89.5%.
- **α** matters little below 0.1. α = 1 is clearly worse because it adds more than 12,000 imaginary counts to every tag, which swamps the real counts of all but the most frequent tags.
- **k = 1** is slightly better than k = 2 because it keeps more words in the vocabulary.

All settings are in `Output/tuning_results.csv`.

## 5. Comparison with the baseline

The most-frequent-tag baseline was also scored on validation (`Output/baseline_validation.csv`). Its result depends on which words count as known:

| System | Validation accuracy |
|---|---|
| Baseline, known = training words seen at least twice | 78.5% |
| HMM, one `<UNK>` (α = 0.001, k = 1) | 78.9% |
| Baseline, known = every training word | 81.5% |
| **HMM, unknown-word classes (α = 0.01, k = 1)** | **85.3%** |

With one `<UNK>`, the HMM loses to the stronger baseline, which remembers the tags of words seen only once. With classes, the HMM beats both. The baseline has no unknown-word classes, so the gain over it comes from the classes as well as from the transition model.

These are validation scores, and the settings were chosen on the same data. The final result is the test-set score in Task 5.
