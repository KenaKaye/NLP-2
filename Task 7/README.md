# Task 7: error analysis

From the repository root, after Tasks 1 to 6 have been run:

```
python "Task 7/error_analysis.py"
```

It takes a few seconds. Nothing is retrained and nothing is re-decoded: the script reads the predictions that Task 5 (WIC test) and Task 6 (GPAC manual sample) already saved, adds the training counts from Task 1, and writes the evidence that `task7_report.md` uses.

| Output | Contents |
| --- | --- |
| `task7_report.md` | The analysis: 13 analysed errors, the seven causes, improvement suggestions (Chapter 5, error analysis) |
| `Output/error_cases.tsv` | The analysed errors: sentence, gold, predicted, unknown or not, `<UNK>` class used, training tag counts of the word, cause |
| `Output/wic_error_summary.json` | WIC test: share of errors on unknown words, rare-tag accuracy, top confusions among unknown words, the ነው counts |
| `Output/gpac_error_summary.json` | GPAC sample: accuracy on known and unknown words, share of errors on unknown words, top confusions |
| `Output/gpac_errors.tsv` | Every wrongly tagged GPAC token with flags (unknown, ends in `?`, spelling variant of a known word) |
| `Output/gpac_spelling_rescue.json` | How many unknown GPAC tokens become known after a spelling or `?` fix (measurement only, the tagger is not changed) |
| `Output/smoothing_mass.csv` | Share of each tag's emission mass that comes from the +α term, for α = 1, 0.1, 0.01 |

Inputs it needs: `Task 1/Output/train.tsv`, `Task 2/Output/tuning_results.csv`, `Task 2/Output/hmm_meta.json`, `Task 5/Output/test_predictions.tsv`, `Task 6/Output/gpac_manual_scored.tsv`. Optional: `Task 6/Output/gpac_tagged.tsv` (for the spelling-rescue estimate) and `gpac_sentences.tsv` (for full sentence text).

To analyse another error, add a line `(source, sentence_id, position, cause)` to `CASES` in `error_analysis.py` and run it again.
