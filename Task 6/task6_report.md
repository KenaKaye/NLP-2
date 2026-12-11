# Task 6: application of the tagger to GPAC

Produced by `python "Task 6/gpac_pipeline.py" prepare --gpac PATH_TO_GPAC.txt` (application) and `python "Task 6/gpac_pipeline.py" score` (evaluation). The two parts are kept in separate files.

## A. Application: automatic tagging of 500 GPAC sentences

**Selection and segmentation.** The GPAC text file was read in 1 MB blocks and cut into sentence-sized pieces at the sentence-end marks ። ! ? ፧ or at a line break. A piece was kept only if it had 5 to 40 words, at most 1,500 characters, and at least 80% Ethiopic characters. This removes very long lines, Latin-script text and noise. 791,932 pieces passed the filter. From them, 2,000 were drawn at random in one pass (reservoir sampling, seed 42). Each was then tokenised with the same Task 1 rules as the tagger (shared tokeniser from Task 4). Sentences with fewer than 4 or more than 40 tokens, and repeated sentences, were dropped. The rest were shuffled and the first 500 kept.

**Tagging.** Each sentence was tagged with the saved Task 2 HMM and the Task 3 Viterbi decoder. No retraining was done. Words outside the training vocabulary are mapped to their `<UNK>` class, exactly as in training.

| Item | Value |
|---|---|
| Sentences | 500 |
| Tokens | 8,018 |
| Unknown tokens | 3,742 (46.67%) |
| Unknown word types | 3,310 |
| WIC test set, for comparison | 18.4% unknown |

Output: `Output/gpac_tagged.tsv` (Sentence ID, Word, Predicted tag), `Output/gpac_sentences.tsv` (the selected sentences) and `Output/gpac_unknown_stats.json`.

**Unknown tokens, examples.** The most frequent are ሕዝብ (16), እኔ (11), መንግሥት (10), ነው? (8), ዓመት (8), ሥራ (7), እኛ (7), እዚህ (6), እንዲህ (6), ብዬ (6), ይሆን? (6), ነዉ (6) and ታዲያ (5). They fall into three groups: pronouns and particles of spoken or narrative text that WIC news does not contain (እኔ, እኛ, እዚህ, ታዲያ), spelling variants of words WIC writes differently (ሕዝብ, መንግሥት, ዓመት, ሥራ, ነዉ), and words with a `?` attached (ነው?, ይሆን?). See Task 7 for the analysis.

## B. Evaluation: manual sample

**Sample.** 30 sentences were drawn at random from the 500 (seed 42), 517 tokens. The annotation sheet (`Output/gpac_manual_template.tsv`) did not show the model's predictions, so the annotators were not influenced by them.

**Annotators.** Two annotators tagged every token independently with the WIC tagset: annotator 1 was Bethelhem Melsse and annotator 2 was Biruk Dereje. The final gold tag for each token (`gold_final`) was agreed by the two annotators after comparing their tags.

**Agreement check.** On the tokens tagged by both annotators, they chose the same tag in **78.63%** of cases, and Cohen's kappa is **0.758**. Most disagreements are the same distinctions that confuse the HMM (for example V against VP, and NP against VP), which shows that the WIC tagset has fine, partly subjective boundaries.

**Skipped tokens.** 7 of the 517 tokens (1.4%) were glued by the tokeniser across a full stop or a missing space, for example `ይረሳል።ቃልን`, and could not be given one tag. They were marked SKIP and left out of the scoring, which uses 510 tokens. This is a tokenisation effect and is reported in Task 7.

**Results against `gold_final`.**

| Metric | Value |
|---|---|
| Tokens scored | 510 |
| Accuracy | 75.49% |
| Macro F1 | 0.4885 |
| Weighted F1 | 0.7429 |
| Accuracy on known words (273 tokens) | 90.48% |
| Accuracy on unknown words (237 tokens) | 58.23% |

Accuracy is 10.4 points below the WIC test set (85.92%). Macro F1 is low because the sample is small and many tags occur only once or twice, so one wrong token moves their F1 a lot. These figures show a pattern and are not precise estimates.

Output: `Output/gpac_manual_template.tsv` (annotations), `Output/gpac_manual_scored.tsv` (token by token) and `Output/gpac_manual_results.json`.
