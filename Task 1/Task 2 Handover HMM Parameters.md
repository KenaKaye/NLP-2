# Task 2 Handover: HMM Parameters

Prepared 2026-12-06. Task 1 is complete. This note covers what Task 2 starts from and what Task 2 must do.

## 1. What Task 1 gave you

All files are in Google Drive, folder `NLP 2/task1_output/`:

- **train.tsv**, **validation.tsv**, **test.tsv**: one row per token. Columns: `sentence_id, article_id, is_title, word, tag`.
- **summary\_table.csv**: counts per subset.
- **article\_split.json**: which articles are in which subset (seed 42).
- **task1\_report.md**: every preprocessing decision, with counts.

Read the files with `encoding='utf-8'`. Do not open or save them in Excel, which re-encodes the Amharic and breaks it.

## 2. Numbers

| Subset | Articles | Sentences | Tokens | Word types |
| --- | --- | --- | --- | --- |
| Train | 852 | 6,417 | 158,776 | 29,083 |
| Validation | 106 | 847 | 21,217 | 7,810 |
| Test | 107 | 814 | 20,526 | 7,472 |
| **Overall** | **1,065** | **8,078** | **200,519** | **33,892** |

There are **31 tags**, WIC's own labels, unchanged.

## 3. Rules to keep

- A sentence ends after `።` or `!`. That mark is the last token of the sentence.
- Never count a tag transition across two sentences.
- Punctuation keeps its WIC tag (mostly `PUNC`).
- A spaced unit such as `ኪሎ ሜትር` is one token with one tag.
- Headlines are included as sentences. Filter on `is_title` if you need to exclude them.
- The romanisation column is not used.
- Apply no extra normalisation.

## 4. Task 2: estimate from train.tsv only

1. **π(t):** the share of training sentences whose first tag is t.
2. **A(t′ → t):** count tag pairs inside sentences only. The denominator counts t′ only where it has a next tag, so the last tag of each sentence is not counted.
3. **B(t, w):** C(t, w) / C(t).
4. **Add-α smoothing**, so no probability is zero:
   - π and A: (count + α) / (denominator + α·|T|).
   - B: (C(t, w) + α) / (C(t) + α·(|V| + 1)). The +1 is for `<UNK>`.
   - Try α = 1, 0.1 and 0.01. Report validation accuracy for each.
5. **Unknown words:** replace training words with frequency ≤ k by `<UNK>`. Choose k in {1, 2} on validation. At test time, map any word not in V to `<UNK>`.
6. **Test set:** used once, at the end. Choose α and k on validation only.

**Deliverables:** π as a table; A as a 31 × 31 CSV and a heatmap; B as the top words per tag, with the full B saved to file; the counting and smoothing code; and a short explanation of each estimate.

## 5. Task 3 essentials: Viterbi in log space

- Write Viterbi yourself. NumPy is allowed. No HMM or tagging library.
- Start: V₁(t) = log π(t) + log B(t, w₁).
- Recursion: Vᵢ(t) = max over t′ of \[Vᵢ₋₁(t′) + log A(t′ → t)\] + log B(t, wᵢ). Store the best t′ as the backpointer.
- End: take the argmax of Vₙ(t). Then backtrack.
- Complexity: O(n·|T|²) time, O(n·|T|) memory. State this in the report.
- Underflow demo: multiply about 40 probabilities near 10⁻⁵ in raw form (result 0.0) and show the log score next to it.
- Worked example: one 3 to 4 word sentence, with tables for π, A and B, the V matrix, backpointers, the final argmax and the backtrack. Your code's output must match the hand trace.
- Tag at least three Amharic sentences, one of them with an unknown word.

## 6. Known limits from Task 1

- **Sentence boundaries are inferred.** WIC has no sentence tags. Label this "Partly met" in the write-up.
- **Test set in the format scan.** The cleaning rules came from a scan of the whole file, test articles included. The test set did not influence any modelling choice. Label this "Partly met" too.
- Sentence and token counts differ slightly from the spec's rough figures (about 210,000 tokens and about 30 tags). The measured counts are the ones to use.

## 7. Where to look

- Notebook: `Task1_WIC_Preprocessing.ipynb` (Google Drive, or the copy in the project files).
- Decisions D1 to D12, and the rules R1 to R10 for Task 4: `Task1_Decisions_and_Plan.md`.
- Tokenisation for Tasks 4 and 6 must follow rules R1 to R3 exactly, using one shared function.
