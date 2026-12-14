# Task 1 report: WIC preprocessing

Input file: `wic.vert` (MD5 `46c643a5e812f7ccbb2eeeee2bcaccda`). Random seed: 42.

## 1. Corpus structure (inspected before parsing, spec 3.1)

| Item | Finding |
|---|---|
| Lines in file | 204,821 |
| Markup lines | `<doc`: 1,065, `<title`: 1,065, `</title`: 1,065, `<dateline`: 1,065 |
| Article start tags | 1,065; an article runs until the next `<doc>` or end of file |
| Article end tags | none |
| Sentence tags | none; sentence boundaries are inferred (section 3) |
| Token line layout | word TAB tag TAB romanisation; lines by field count: 2 fields: 16, 3 fields: 200,545 |
| Punctuation | tag `PUNC`; sentence marks `።` and `!` |
| Valid tags | 31 distinct |
| Malformed lines | invalid tag values: `1` (13), `::` (1), `1 298` (1), `75` (1); empty-word lines: 31 |
| Spaced tokens | 5,439 |
| Sentence marks glued to other text | 20 |

## 2. Preprocessing decisions and counts (spec rule 5)

| ID | Decision | Count | Log key |
|---|---|---|---|
| D1 | Standalone `።` or `!` tokens kept as the last token of a sentence | 8058 | boundary_mark |
| D1b | Sentence mark glued to other text split into its own PUNC token | 20 | glued_marks_split |
| D1b | Text piece of a glued token tagged PUNC dropped (mis-tag) | 16 | glued_text_dropped_punc_tag |
| D2 | Punctuation token with missing tag repaired to PUNC | 1 | repaired_punct_missing_tag |
| D2 | Line with invalid tag dropped | 15 | invalid_tag |
| D2 | Line with missing tag column dropped | 0 | missing_tag_column |
| D2 | Line with wrong column count dropped | 0 | wrong_column_count |
| D2b | Line with empty word dropped | 31 | empty_word |
| D2 | Blank line dropped | 0 | blank_line |
| D3 | Spaced units kept as one token | 5424 | spaced_units_kept |
| D4 | Headline sentences included and flagged is_title = 1 | 1068 | computed from sentences |
| D5 | PUNC tokens kept with their WIC tag | 13787 | computed from output |
| D6 | Original WIC tagset kept unchanged (no renames or merges) | 31 | tagset check passed (notebook section 7; section 4 below) |
| D7 | Romanisation column dropped (spec format is word, tag) | 200514 | romanisation_values_dropped |
| D8 | Articles split 80/10/10 by article, seed 42 | 1065 | article_split.json |
| D12 | Lines containing bytes that are not valid UTF-8 (read as cp1252) | 8 | cp1252_fallback_lines |
| D12 | C1 control characters mapped to cp1252 characters | 8 | c1_chars_mapped |
| D12 | Replacement characters produced by decoding | 0 | replacement_chars |
| Markup | Dateline metadata lines skipped (not tokens) | 1065 | dateline_skipped |

## 3. Sentence boundaries (spec rule 2)

The WIC file has no sentence tags, so sentence boundaries are inferred from punctuation (D1), from the start and end of headline blocks (D4), and from article boundaries. The count of sentences closed for each reason is below.

| Reason | Meaning | Sentences |
|---|---|---|
| mark | standalone `።` or `!` token | 8058 |
| glued_mark | mark split out of a glued token (D1b) | 20 |
| title_end | end of a headline block | 0 |
| title_start | headline block began while a sentence was open | 0 |
| article_end | next article started, closing the last sentence of the previous article | 0 |
| eof | end of file | 0 |

Sentences without a final `።` or `!`: 0. Every headline and article ends with a mark, so no sentence closes for title_end, article_end or eof; those reasons are kept in the table to show the check was run.


## 4. Tag inventory and tag mapping (Task 1.3, spec rule 4)

| Tag | Count | Share (%) |
|---|---|---|
| N | 71,283 | 35.549 |
| NP | 33,456 | 16.685 |
| VP | 15,411 | 7.686 |
| PUNC | 13,787 | 6.876 |
| V | 12,535 | 6.251 |
| ADJ | 8,925 | 4.451 |
| VREL | 7,481 | 3.731 |
| NUMCR | 5,791 | 2.888 |
| PREP | 5,536 | 2.761 |
| VN | 5,236 | 2.611 |
| NC | 4,627 | 2.308 |
| NUMP | 2,520 | 1.257 |
| NPC | 2,376 | 1.185 |
| ADV | 2,306 | 1.150 |
| ADJP | 2,281 | 1.138 |
| PRONP | 1,514 | 0.755 |
| CONJ | 1,371 | 0.684 |
| PRON | 1,042 | 0.520 |
| AUX | 1,001 | 0.499 |
| VPC | 864 | 0.431 |
| NUMOR | 256 | 0.128 |
| ADJC | 233 | 0.116 |
| VC | 190 | 0.095 |
| UNC | 170 | 0.085 |
| ADJPC | 95 | 0.047 |
| PRONPC | 80 | 0.040 |
| PRONC | 67 | 0.033 |
| NUMPC | 49 | 0.024 |
| NUMC | 29 | 0.014 |
| PREPC | 5 | 0.002 |
| INT | 2 | 0.001 |

Mapping before and after: identity. No WIC tag was renamed or merged. The non-tag values in the malformed lines listed in section 1 are not tags and are removed with those lines.


## 5. Summary by subset (spec 3.2)

| Subset | Articles | Sentences | Tokens | Word types | Tag types | Headline sentences |
|---|---|---|---|---|---|---|
| train | 852 | 6,417 | 158,776 | 29,083 | 31 | 854 |
| validation | 106 | 847 | 21,217 | 7,810 | 30 | 106 |
| test | 107 | 814 | 20,526 | 7,472 | 30 | 108 |
| overall | 1065 | 8,078 | 200,519 | 33,892 | 31 | 1068 |

## 6. Article split (spec 3.2)

Seed 42. Articles were sorted, shuffled with Python's `random.Random(42)`, then assigned: train 852 (80%), validation 106 (10%), test 107 (10%). No article appears in more than one subset.


## 7. Test set and anomaly counts (spec 3.2)

The cleaning rules are structural: they handle format anomalies only, and they are applied identically to every subset. They were chosen from a scan of the file's format (section 1), not from any model or evaluation result. The test set was not used for any modelling choice. Per-subset anomaly counts are below.

| Subset | blank_line | empty_word | missing_tag_column | invalid_tag | wrong_column_count | repaired_punct_missing_tag | glued_marks_split | glued_text_dropped_punc_tag |
|---|---|---|---|---|---|---|---|---|
| train | 0 | 23 | 0 | 11 | 0 | 1 | 12 | 10 |
| validation | 0 | 6 | 0 | 1 | 0 | 0 | 6 | 4 |
| test | 0 | 2 | 0 | 3 | 0 | 0 | 2 | 2 |

## 8. Requirement checks

| Requirement | Status | Evidence |
|---|---|---|
| 3.1 inspect the file before coding and document it | Met | Section 1; `inspection.json` |
| 3.1 rule 1: sentences as ordered sequences | Met | Section 3; `train/validation/test.tsv` |
| 3.1 rule 2: keep word order and sentence boundaries | Partly met | Word order is preserved. The file has no sentence tags, so boundaries are inferred, not kept (section 3). |
| 3.1 rule 3: exactly one tag per token; malformed fixed or dropped and counted | Met | Section 2; each token checked against the tag pattern |
| 3.1 rule 4: keep the WIC tagset | Met | Section 4; tagset check passed |
| 3.1 rule 5: log every corpus-changing decision with its count | Met | Section 2; `preprocessing_log.json` |
| 3.2: article-level split, 80/10/10, no article in two subsets | Met | Section 6; assertion in the split cell |
| 3.2: seed fixed and reported | Met | seed in preprocessing_log.json and article_split.json |
| 3.2: sentences and tokens reported per subset | Met | Section 5; `summary_table.csv` |
| 3.2: test set used for no design choice | Partly met | No modelling choice used the test set, but the cleaning rules came from a format scan of the whole file, test articles included (section 7; `anomalies_by_subset.csv`). |
| Task 1.1: parse into (word, tag) sentences | Met | Section 3 |
| Task 1.2: punctuation decided and documented | Met | Section 2 (D1, D1b, D2, D5); punctuation report |
| Task 1.3: tag inventory with count and share | Met | Section 4; `tag_inventory.csv` |
| Task 1.4: article-level train/validation/test split | Met | Section 6; `article_split.json` |

## 9. Deviations and limitations

- Sentence boundaries are inferred, not read from the file (rule 2 says to keep the original boundaries, but WIC has no sentence tags). This is recorded in section 3.
- The measured counts differ from the approximate figures in the spec: 200,519 tokens, and 31 tags (the spec says about 30). The measured values are reported, as the spec asks.
- The romanisation column is dropped (D7). It is not part of the (word, tag) format.
