# Task 4: integrated Amharic POS tagger

A command-line tool, with an optional window, that tags raw Amharic text using the saved HMM. It never retrains.

1. Loads π, A and B, the vocabulary and the unknown-word classes from `Task 2/Output/`, and the merge lexicon from `Task 4/Output/merge_lexicon.json`.
2. Reads Amharic text (command-line argument, file, typed input or the window).
3. Tokenises it with the shared Task 1 rules R1 to R3 (`tokenizer.py`).
4. Runs the Task 3 Viterbi decoder (`Task 3/viterbi.py`) once per sentence, so no transition crosses a sentence boundary.
5. Prints each word beside its predicted tag, and marks words outside the training vocabulary with `<UNK>` and the class they were mapped to.

## Setup

Python 3 with NumPy (Matplotlib is only needed for Tasks 2 and 5). From the repository root:

```
pip install -r "Task 2/requirements.txt"
```

The window uses Tkinter, which comes with the standard Windows and macOS Python installers.

## Usage

Run from the repository root.

| Command | What it does |
| --- | --- |
| `python "Task 4/tagger.py" "ተማሪዎቹ ወደ ትምህርት ቤት ሄዱ።"` | Tag the text given on the command line |
| `python "Task 4/tagger.py" --file input.txt` | Tag a UTF-8 text file |
| `python "Task 4/tagger.py"` | Type one line at a time; an empty line quits |
| `python "Task 4/tagger.py" --gui` | Open the window: type text and press **Tag** (or Ctrl+Enter). `<UNK>` rows are highlighted. |
| `python "Task 4/tagger.py" --demo` | Tag `demo_sentences.txt` and write `Output/demo_output.md` |
| `python "Task 4/tokenizer.py"` | Rebuild the merge lexicon from `train.tsv` and re-tune it on validation |

Example output:

```
Sentence 1: 8 tokens, 3 <UNK>, log score -62.14
  ተማሪዎቹ     N
  ዛሬ        ADV
  ጠዋት       N       <UNK>  (as <UNK:ጠ_>)
  ወደ        PREP
  ትምህርት ቤት  N
  በእግር      NP      <UNK>  (as <UNK:በ_ር>)
  ሄዱ        N       <UNK>  (as <UNK:ሄ_>)
  ።         PUNC
```

`<UNK:ጠ_>` means the word was unknown and was mapped to the class "starts with ጠ". `<UNK>` alone means no class fitted. The classes are defined in `Task 2/word_lookup.py`.

On Windows, Amharic shows correctly in Windows Terminal. The old console window may show boxes, which is a font problem only: the tags are still right. Use `--gui` or `--file` in that case.

## Tokeniser (shared with Task 6)

`tokenizer.py` implements the rules fixed in Task 1 (`Task 1/Task1_Decisions_and_Plan.md`, rules R1 to R3, R7 and R10). The GPAC pipeline should import `tokenize` and `MergeLexicon` from it, so that both tasks tokenise identically.

| Rule | Implementation |
| --- | --- |
| R1 | Split on whitespace, then split `። ! ፣ ፤ " / ፡` off the start and end of each word. Interior characters and hyphens are kept (`ስነ-` stays whole). |
| R2 (D9) | Greedy longest-match merge of adjacent words into spaced units seen in training (`ምክር ቤት`, `የአዲስ አበባ`). |
| R3 | A sentence ends after `።` or `!`, which stays as its last token. |
| R7 | No other normalisation. |

**Order.** R2 says to merge before splitting. The tool splits edge punctuation first and then merges, so that a unit at the end of a sentence (`ኪሎ ሜትር።`) still merges. For words without edge punctuation the two orders give the same result.

**Lexicon (D9), built from the training split only.** There are 1,926 spaced units in `train.tsv` whose parts are unchanged by R1. Merging all of them made tokenisation *worse*. Many units, such as `ዋልታ ኢንፎርሜሽን ማእከል`, appear once as a single token but over 100 times as separate tokens. So each unit gets a *share*: how often WIC writes its words as one token, out of all the times they occur next to each other in training. Two settings were tuned on validation:

- `min_share`: keep a unit only if its share is at least this value.
- `max_len`: the longest unit, in words.

The score is agreement with WIC's gold tokens. Each validation sentence is joined into plain text, tokenised again, and its token spans are compared with the gold spans (`Output/lexicon_tuning.csv`).

| min_share | max_len | Units | Token F1 | Sentences tokenised exactly |
| --- | --- | --- | --- | --- |
| any | 1 (no merging) | – | 95.81% | 52.8% |
| 0.0 (all units) | 4 | 1,926 | 95.26% | 50.1% |
| **0.5** | **4** | **1,706** | **97.02%** | **64.8%** |
| 0.67 | 4 | 1,493 | 97.02% | 63.6% |
| 0.8 | 4 | 1,467 | 96.79% | 61.9% |
| 0.9 | 4 | 1,442 | 96.62% | 60.6% |

Selected: `min_share = 0.5`, `max_len = 4`. This is the best F1; units of 5 and 6 words never change the result. The remaining mismatches are mostly spaced units never seen in training, such as names and numbers like `6 ሚሊየን 876 ሺ`, which no lexicon built from training can know. The test split was not used.

## Demonstration on sentences not in WIC

`demo_sentences.txt` holds six inputs (seven sentences, 60 tokens) written for this demo. `--demo` checks that none of the tokenised sentences equals any of the 8,078 WIC sentences, then writes `Output/demo_output.md`. The inputs cover:

- a merged spaced unit (`ትምህርት ቤት`, `የአዲስ አበባ`)
- `።` glued to the last word
- `፣` and quotation marks glued to words
- digits with a prefix (`በ2025` → `<UNK:በ+digit>`)
- two sentences on one line, one ending with `!`

21 of the 60 tokens (35%) are unknown to the model, far more than the 18% in the WIC test set. Everyday vocabulary such as `ሄዱ` "they went" and `ጠዋት` "morning" is rare in WIC news text, so some unknown verbs get noun tags, for example `ሄዱ` → N. Task 7 discusses this domain effect.

## Files

| File | Contents |
| --- | --- |
| `tagger.py` | The tool: command line, `--file`, interactive input, `--gui`, `--demo` |
| `tokenizer.py` | Shared tokeniser (R1 to R3) and the lexicon builder and tuner |
| `demo_sentences.txt` | Demo input, not from WIC |
| `Output/merge_lexicon.json` | The lexicon the tool loads: units, `max_len`, `min_share` |
| `Output/lexicon_tuning.csv` | Validation results for every `min_share` and `max_len` |
| `Output/demo_output.md` | Tagged demo sentences |
