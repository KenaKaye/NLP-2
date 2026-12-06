# Task 1: Corpus Preprocessing. Decisions and Plan

Project: Amharic POS Tagger with HMM and Viterbi (NLP Assignment 2, group)
Scope of this document: all decisions made so far, and how each of the four Task 1 subtasks will be done.

---

## 1. What the WIC file looks like (measured)

Source: `wic.vert` (uploaded as `ae5bf695-wic.vert`; the spec names `wic.vert.gz`, the code accepts either).

| Item | Value |
|---|---|
| Total lines | 204,821 |
| Markup lines (start with `<`) | 4,260 |
| Articles (`<doc id=...>`) | 1,065 |
| Token lines | 200,561 (200,545 well-formed, 16 malformed) |
| Columns per token line | `word TAB TAG TAB romanisation` |
| Sentence tags | None. Boundaries must be inferred from punctuation. |
| Article-end tags | None (no `</doc>`). Next `<doc>` line closes the previous article. |
| Ethiopic full stop `።` | 8,045 tokens |
| Tokens containing spaces | 5,439 (e.g. `ኪሎ ሜትር`, `6 ሚሊየን 876 ሺ`) |

Markup per article:
- `<doc id="...">`: starts the article; the id is the article identifier.
- `<title>`: starts the headline block. Headline tokens follow, then `</title>`.
- `<dateline place="..." month="..." date="..." />`: metadata, ignored.

Malformed lines (47 total):
- 31 lines with an empty word (D2b)
- 15 lines with a bad tag: 13 with tag `1`, 1 with tag `75`, 1 with tag `1 298` (D2)
- 1 line `።` with tag `::` (the tag is missing; the token is clearly punctuation, repaired per D2)

Glued sentence marks (D1b): 20 tokens contain `።` or `!` glued to other text.

Control characters: 8 tokens contain C1 control characters such as `\x93` and `\x97`, most likely mis-encoded quotes and dashes. They are kept unchanged and reported, because changing them would count as normalisation (rule R7 for Task 4).

---

## 2. Decisions

| # | Topic | Decision | Reason |
|---|---|---|---|
| D1 | Sentence boundaries | A sentence ends after `።` or `!`. The boundary token stays as the last token of the sentence. | The corpus has no sentence tags. `።` is the standard Amharic full stop. |
| D1b | Glued sentence marks | A mark glued to other text (e.g. `ተዋቀረ ።`, 20 cases) is split: the mark becomes its own `PUNC` boundary token and the text keeps its WIC tag. If that tag is `PUNC`, the text piece is a mis-tag and is dropped (16 cases). | Without this, 14 sentences ran into the next one. |
| D2 | Malformed lines | The single `።` line with no tag gets tag `PUNC`. The other 15 lines with bad tags (`1`, `75`, `1 298`) are dropped. All counts are logged. | Spec rule 3 requires fixing or dropping malformed tokens and reporting how many. |
| D12 | Encoding | The Drive file mixes encodings. In eight lines the word column holds the curly quotes and dashes as UTF-8 (`C2 93`, `C2 97`), and the romanisation column holds raw single bytes (`0x93`, `0x97`). The file is decoded byte by byte: invalid bytes are read as Windows-1252, and C1 control characters (U+0080–U+009F) map to their Windows-1252 characters. The eight word tokens become `“ — ‘` and the counts are logged. |
| D2b | Blank-word lines | 31 lines have an empty word (e.g. `\tPUNC\t`). They sit mid-sentence, the word is lost in WIC, and they cannot be recovered, so they are dropped and counted. | Same spec rule as D2. |
| D3 | Spaced tokens | Keep each spaced unit as one token with one tag. | Matches WIC's own annotation and the one-tag-per-token rule. The Task 4 tool handles these via the merge lexicon (D9). |
| D4 | Headlines | Include headlines as sentences. Each one is flagged with `is_title = 1` so it can be excluded later. | Headlines are tagged like body text. The flag keeps the choice reversible. |
| D5 | Punctuation | Keep all PUNC tokens with their WIC tag, as the spec recommends. | Punctuation carries boundary information. |
| D6 | Tagset | Keep all WIC tags unchanged. No renaming or merging. | Spec rule 4. Tags are reported exactly as WIC defines them. |
| D7 | Romanisation column | Drop it. | The spec's format is (word, tag). It is not used by the HMM. |
| D8 | Article split | Random split by article, seed 42. Shuffle the sorted article ids, then 852 go to train, 106 to validation and 107 to test. | Spec 3.2: split by article so no article spans two subsets. |
| D9 | Multi-word units in Task 4 and GPAC | Option 1: greedy longest-match merge against a lexicon of spaced units built from the training split only. Maximum unit length is tuned on validation. | Lets user input match the model's vocabulary without leaking test data. |
| D10 | Input file | The notebook accepts `wic.vert` or `wic.vert.gz`, read from Google Drive folder `NLP 2`. | Matches the upload the group has. |
| D11 | Output format | One TSV per subset with columns `sentence_id, article_id, is_title, word, tag`, plus a summary table and a preprocessing log. | Long format keeps sentence order and article provenance (spec rule 1 and 2). |

---

## 3. Plan for each subtask

### Subtask 1: Parse the corpus into sentences of (word, tag) pairs

Steps:
1. Read the file line by line (gzip-aware).
2. Track state: current article id, whether inside `<title>`, and the current sentence buffer.
3. On `<doc id=...>`: close any open sentence, record the article id.
4. On `<title>` / `</title>`: set `is_title` on the headline block.
5. On `<dateline ... />`: skip.
6. On a token line: split on TAB. If it has exactly three fields, use word = field 1 and tag = field 2 (field 3 dropped per D7). Otherwise apply D2.
7. Append (word, tag) to the sentence buffer. If the word is `።` or `!`, close the sentence.
8. Never count a transition across sentences. Sentences never span articles or the title/body boundary.

Output: list of sentences, each with article id, `is_title`, and an ordered list of (word, tag) pairs.

Checks:
- Total token count before and after cleaning matches the log.
- Each article id appears in exactly one split (checked in subtask 4).

### Subtask 2: Punctuation handling

Documented rule (D1, D2, D5):
- `።` and `!` end sentences and are kept as the final token of that sentence.
- Other PUNC tokens (`፣`, `፤`, `"`, `/`, `-`, `፡`, and similar) stay inside the sentence with their WIC tag.
- Observed quirk to document, not change: the token `ስነ-` is tagged `PUNC` in WIC. It is kept as WIC gives it.
- Spaced units containing punctuation are kept whole (D3).

Output: a short table of punctuation tokens with counts, and the list of boundary characters.

### Subtask 3: Tag inventory

- Count every tag over the cleaned corpus, overall and per subset.
- Report count and share (percent) per tag, sorted by frequency.
- Expected: about 30 valid WIC tags. The exact number is measured, not assumed.
- Junk tags from malformed lines (`1`, `75`, `1 298`, `::`) are excluded from the inventory and listed in the log.

Output: tag inventory table (tag, count, share), and a note on excluded tags.

### Subtask 4: Article-level train, validation and test split

- Collect the 1,065 article ids and sort them.
- Shuffle with `random.Random(42)`.
- Assign the first 852 to train, the next 106 to validation, and the last 107 to test.
- Build the three subsets from article ids, so each article goes to exactly one subset.
- Report sentences, tokens, word types and tags per subset, and overall.
- Check that the intersection of article ids across subsets is empty.

Output: three processed TSV files (train, validation, test), the summary table, and the seed and article lists saved to disk.

---

## 4. Deliverables for Task 1

1. `train.tsv`, `validation.tsv`, `test.tsv`: sentence-level word-tag files with columns `sentence_id, article_id, is_title, word, tag`.
2. Summary table: sentences, tokens, word types, tags, per subset and overall.
3. Preprocessing log: every decision (D1 to D11) with its count.
4. Tag inventory table with count and share per tag.
5. Split record: seed and article ids per subset.

---

## 5. Reproducibility

- One notebook run regenerates all Task 1 outputs from the raw `.vert` file in Google Drive.
- Random seed fixed at 42.
- Outputs are written to `NLP 2/` on Drive.

---

## 6. Measured results (formerly open items)

- Sentences: 8,078 overall (train 6,417, validation 847, test 814).
- Tokens: 200,519 overall (train 158,776, validation 21,217, test 20,526).
- Word types: 33,892 overall (train 29,083, validation 7,810, test 7,472).
- Tags: 31 distinct WIC tags. Shares are in `tag_inventory.csv`.
- Spaced units: 5,424 tokens kept as one token (D3). The per-subset split of spaced units for the D9 lexicon is still to be counted in Task 4.

## 7. Notes for later tasks

Rules fixed in Task 1 that the Task 4 tool (and GPAC tagging, Task 6) must follow:

| Rule | Requirement for Task 4 | Source |
|---|---|---|
| R1. Tokenisation | Split input on whitespace. Split the punctuation characters `። ! ፣ ፤ " / ፡` off the edges of a word into their own tokens, so they match the PUNC tokens in WIC. Do not split interior hyphens: WIC keeps `ስነ-` as one token, so follow WIC. | D5, D1 |
| R2. Spaced units | Before splitting, greedy longest-match merge of adjacent words against the D9 lexicon (built from the training split only; maximum unit length tuned on validation). Merge first, then apply the rest of the rules. | D3, D9 |
| R3. Sentence boundaries | Split input sentences after `።` or `!`. The boundary token stays as the last token of the sentence. | D1 |
| R4. No transitions across sentences | Viterbi runs once per sentence, never across the boundary. | Spec 5.2 |
| R5. Tag set | Output tags are WIC's own labels, unchanged. No renaming or merging. | D6 |
| R6. Unknown words | Any word not in the training vocabulary V maps to `<UNK>` before Viterbi. Training words with frequency ≤ k also map to `<UNK>`, with k tuned on validation. The same mapping is used at training and at tagging time. Unknown words are marked in the output (Task 4 requirement 5). | Spec 4 E, Task 4 |
| R7. No extra normalisation | The tool applies no lowercasing, stripping or other normalisation beyond R1 to R2. Task 1 applies none either. | D5, D6 |
| R8. Romanisation | The tool takes Amharic text only. The WIC romanisation column is not used. | D7 |
| R9. Saved parameters | The tool loads π, A, B, the vocabulary, the k value, the maximum merge length and the D9 lexicon from disk. It never retrains. | Task 4 requirement 1 |
| R10. Shared code | R1 to R3 come from one shared tokeniser function, used by the Task 1 notebook, the Task 4 tool and the GPAC pipeline. Any change to it must be applied to all three. | Spec 5.5 |

Test-set rule: the test split is used once, for the final evaluation. The D9 lexicon, the maximum merge length and k are chosen on validation only.

---

## 8. Steps to run the Task 1 notebook

### Before you start

1. In Google Drive, open the folder `NLP 2` at the root of My Drive. The name must match exactly, including the space.
2. Keep exactly one WIC corpus file in that folder: `wic.vert` or `wic.vert.gz`. The notebook stops with an error if it finds zero or several. Its name must contain `wic`.
3. Use the copy downloaded from Drive, not a copy from your computer. The expected file is:
   - MD5: `46c643a5e812f7ccbb2eeeee2bcaccda`
   - Size: 5,015,411 bytes
4. If `NLP 2/task1_output/` exists from an earlier run, delete it. Old files there can be mistaken for new output.

### Running it in Colab

1. Open colab.research.google.com and choose File → Upload notebook. Select `Task1_WIC_Preprocessing.ipynb`.
2. Runtime → Change runtime type → Python 3, CPU. A GPU is not needed.
3. Runtime → Run all. When prompted, sign in to Google and allow Colab to access Drive.
4. The run takes about 1–2 minutes. The notebook is self-contained, so you can run it again after a runtime restart.

### What a correct run shows

Cells are numbered as in the notebook's code cells.

- Cell 1 prints the input file name and MD5 `46c643a5…`.
- Cell 2 prints the raw-file inspection: 204,821 lines and 1,065 article start tags.
- Cell 3 prints `Parsed 8,078 sentences from 1,065 articles`, with `tokens_kept` 200,519.
- Cell 5 prints 852, 106 and 107 articles per subset.
- Cell 9 confirms that the per-subset anomaly counts add up to the log totals.
- Cell 11 writes `preprocessing_log.json`, with `malformed_total` 47.
- Cell 12 writes `task1_report.md`. Cell 13 lists the output files.

### Outputs, in `NLP 2/task1_output/`

| File | Contents |
|---|---|
| `train.tsv`, `validation.tsv`, `test.tsv` | One row per token: `sentence_id, article_id, is_title, word, tag` |
| `summary_table.csv` | Articles, sentences, tokens, word types, tag types and headline sentences per subset |
| `tag_inventory.csv` | Count and share per tag, overall and per subset |
| `article_split.json` | Seed and article ids per subset |
| `anomalies_by_subset.csv` | Malformed and changed lines per subset |
| `inspection.json` | Structure of the raw file, measured before parsing |
| `preprocessing_log.json` | Every corpus-changing decision with its count |
| `task1_report.md` | Written report: decisions, counts, boundaries, tag mapping and requirement checks |

### Checking the output

Run this in a Colab cell. It should print `0` for each file:

```python
import re
for name in ['train', 'validation', 'test']:
    t = open(f'/content/drive/MyDrive/NLP 2/task1_output/{name}.tsv', encoding='utf-8').read()
    print(name, len(re.findall(r'á[‹ˆ‰Œ]|Â[\u0080-¿—“”]', t)))
```

### Troubleshooting

| Symptom | Cause and fix |
|---|---|
| `Expected exactly one WIC .vert or .vert.gz file` | Remove extra files with `wic` in the name from `NLP 2`, then run again. |
| `FileNotFoundError` or no files found in `NLP 2` | The folder name or location is wrong. It must be `My Drive/NLP 2`. |
| `UnicodeDecodeError` | You are running an old notebook. Upload the latest `Task1_WIC_Preprocessing.ipynb`. |
| Amharic in the TSVs looks like `á‹¨…` | The file was re-encoded, usually by opening or saving it in a spreadsheet app. Do not save the TSVs from Excel. Read them with `encoding='utf-8'`, and re-run the notebook. |
| Counts differ from section 6 | Check the MD5 first. A different corpus file gives different counts. |
| Drive mount fails | Runtime → Restart runtime, then Run all again. |

Re-running overwrites the outputs in `task1_output/`. The results are deterministic (seed 42), so a correct re-run produces identical files.

---

## 9. Requirements only partly met

Every other Task 1 requirement is met. Two requirements are only partly met, and the report should label them "Partly met" rather than "Met".

### 9.1 Keep the original sentence boundaries (spec 3.1, rule 2)

- **Requirement:** keep the original word order and the original sentence boundaries.
- **Status:** partly met. Word order is kept exactly.
- **Reason:** the WIC file has no sentence tags, so there are no original boundaries to keep. Boundaries are inferred:
  - a standalone `።` or `!` ends a sentence (D1, 8,058 sentences)
  - a sentence mark glued to other text is split out as its own boundary (D1b, 20 sentences)
  - headline blocks are sentences of their own (D4, 1,068 headline sentences)
  - articles end where the next `<doc>` starts, or at end of file
- **Effect:** the boundaries are a reasonable reading of the text, but they are not taken from the file.
- **For the write-up:** state that the file has no sentence tags, list the inference rules above, and give the count for each rule (the report's section 3 has these).

### 9.2 Test set used for no design choice (spec 3.2)

- **Requirement:** the test set must not influence any design choice.
- **Status:** partly met. The test set was not used for any model or evaluation choice, but it was included in the format scan that set the cleaning rules.
- **Reason:** the rules for malformed lines, glued marks and encoding were chosen after scanning the whole file, test articles included. The scan looked only at file format, and the rules are applied identically to all subsets.
- **Evidence:** `anomalies_by_subset.csv` shows the per-subset counts. The test subset has 2 empty-word lines, 3 invalid-tag lines, 2 glued marks and 2 glued text drops.
- **For the write-up:** state that the rules came from a format scan of the whole file and that the test set had no influence on any modelling choice. Do not describe the test set as untouched.
