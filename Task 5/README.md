# Task 5: WIC test-set evaluation

From the repository root:

```
pip install -r "Task 2/requirements.txt"
python "Task 5/evaluate.py"
```

This takes about half a minute. The script loads the saved Task 2 HMM, decodes the test set with the Task 3 Viterbi code and compares the result with the WIC gold tags. It also scores a most-frequent-tag baseline. Before reading the test set it re-scores validation and stops if the result is not Task 2's 85.33%, so a mismatched model or decoder is caught. Results are deterministic.

The report is `task5_report.md`, written by the script. Its interpretation section was written after reading the results.

| Output | Contents |
| --- | --- |
| `task5_report.md` | Results tables, confusion list and interpretation (Chapter 5, WIC results and baseline) |
| `Output/results.json` | Headline numbers for both systems |
| `Output/per_tag_metrics.csv` | Precision, recall, F1 and support per tag, for the HMM and the baseline |
| `Output/confusion_counts.csv` | Gold × predicted counts |
| `Output/confusion_row_normalised.csv` | The same matrix, each row divided by its gold count |
| `Output/confusion_matrix.png` | Heatmap of the row-normalised matrix |
| `Output/test_predictions.tsv` | Every test token with its gold, HMM and baseline tag (input for Task 7) |

Headline results, from `results.json`:

| System | Accuracy | Macro F1 | Weighted F1 |
| --- | --- | --- | --- |
| HMM | 85.92% | 0.5944 | 0.8568 |
| Most-frequent-tag baseline | 81.77% | 0.5815 | 0.8099 |
