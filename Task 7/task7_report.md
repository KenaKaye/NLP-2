# Task 7: error analysis

Evidence for every number below is in `Task 7/Output/` (written by `error_analysis.py`) and in the Task 2, 5 and 6 outputs. Tags are WIC's own. "Unknown" means the word is not in the HMM vocabulary, so the tagger decodes it from its `<UNK>` class (first and last letter, or digit).

## 1. Where the errors are

| | WIC test | GPAC manual sample |
|---|---|---|
| Tokens scored | 20,526 | 510 (7 more skipped for tokenisation errors) |
| Errors | 2,890 | 125 |
| Accuracy | 85.92% | 75.49% |
| Errors on unknown words | 1,287 (44.5%) | 99 (79.2%) |
| Unknown tokens (share of all tokens) | 3,780 (18.4%) | 237 (46.5%) |
| Accuracy on unknown / known words | 65.95% / 90.43% | 58.23% / 90.48% |

Over all 500 tagged GPAC sentences, 46.7% of the tokens are unknown (3,742 of 8,018), against 18.4% in the WIC test set. This is the whole reason accuracy falls from 85.9% to 75.5%: on known words the tagger is as accurate on GPAC (90.48%, 273 tokens) as on WIC (90.43%), while on unknown words it drops from 65.95% to 58.23% (237 tokens). The GPAC sample is small (30 sentences, annotator agreement 78.6%, Cohen's κ 0.758), so its figures show a pattern and are not precise estimates. Its macro F1 (0.4885) is probably low mostly because many tags occur only once or twice in 510 tokens.

## 2. Analysed errors

Each case is in `Output/error_cases.tsv` with the full sentence. Sentence IDs are the ones in the Task 5 and Task 6 files.

**Case 1: ambiguous word (WIC 104, position 6).** `… ሚኒስትር ዴኤታዎችና ምክትል ሚኒስትሮች ተሹመዋል ።` Gold N, predicted ADJ for **ምክትል** ("deputy"). The word is known and WIC itself is split: 70 training tokens are ADJ, 66 are N. The tag depends on the role the word plays in the phrase (a modifier of the next noun or the head), and the HMM gets only the previous tag (`ዴኤታዎችና`, itself mis-tagged N) and the slightly larger ADJ count. The same split explains the 148 ADJ → N errors, the second most frequent confusion (ወይዘሮ, አምባሳደር, ፕሬዚዳንት, ሚኒስትር).

**Case 2: ambiguous word and label inconsistency (WIC 362, position 10).** `… ትናት እያካሄደ ነው ።` Gold V, predicted AUX for **ነው**. In training, ነው is AUX 507 times and V 38 times. In the test set the gold is V for 13 of 77 occurrences, and the HMM predicts AUX for all 77. Sentence 147 ends `… ድምእ ነው ።` with gold AUX, in almost the same frame. The previous tag does not separate the two uses, and the V label looks partly inconsistent in WIC. We cannot confirm that without a second annotator.

**Case 3: first-order limit (WIC 147, position 2).** `ውሳኔው የተሰጠው በዳኞች ልዩነትና አብላጫ ድምእ ነው ።` Gold VP, predicted VREL for **የተሰጠው**. Training counts are VREL 14 and VP 4, so the emission favours VREL. Whether the word heads a clause (VREL) or is the predicate of a cleft sentence (VP) is settled by `ነው` five words later. A first-order HMM sees only the tag before. Sentence 192 shows the same pattern: **የሚመራ** (gold VP) was seen in training only as VREL (5 times) and NP (once), never as VP. VP ↔ VREL accounts for 233 errors (144 + 89).

**Case 4: unknown word (WIC 9, position 5).** `አሮጌ ጸረ-አውሮፕላን ሚሳይል በሞቃዲሾ ፈንድቶ 14 ሰዎች ሞቱ ።` Gold V, predicted N for **ፈንድቶ**. The word never occurs in training. Its class `<UNK:ፈ_>` carries no verb evidence, and N is by far the most frequent tag (35.5% of training tokens). Over all unknown WIC words the HMM gets 65.95% right, and the five most frequent confusions among them are VP → NP (119), V → N (72), N → VP (71), VREL → NP (66), NP → VP (65): Amharic verb forms with affixes look like nouns to a model that sees only the first and last letter.

**Case 5: unknown word with prefix and suffix (WIC 34, position 2).** `በሀረሪ ለጥንታዊና ባህላዊ ቅርሶች …` Gold NP, predicted NPC for **ለጥንታዊና**. The class `<UNK:ለ_ና>` does exist, so the tagger sees both the prefix ለ- and the conjunction -ና. It then chooses NPC. WIC tags this form NP although it ends in -ና, which is a gold-label subtlety the class cannot resolve. Morphology inside the word (ጥንታዊ "ancient") is invisible. A related case is **ዴኤታዎችና** (WIC 104, gold NC, predicted N): its class `<UNK:ዴ_ና>` was never created in training, so the tagger fell back to `<UNK:ዴ_>` and lost the suffix.

**Case 6: rare tag (WIC 100, position 1).** `በዚህም መሰረት …` Gold PRONPC, predicted PRONP for **በዚህም**. The word is known; in training it is PRONP 55 times, PRON 18 times and PRONPC 15 times, so PRONP wins. PRONPC as a tag has only 59 training tokens (0.037%). The ten rare tags with under 0.5% of the training tokens hold 214 test tokens (1.0%) and are tagged correctly only 28.5% of the time (153 errors). PRONC, PRONPC, NUMC, NUMPC and PREPC all have F1 = 0 (Task 5).

**Case 7: tokenisation in WIC (WIC 56, position 7).** `" ሻእቢያ ህዝቡን በጭንቀትና ፍርሀት ውስጥ ከቷል" አርትራዊ ምሁር ።` Gold V, predicted NP for **ከቷል"**. In WIC the closing quotation mark is attached to the word, so the token is a string never seen in training. The Task 5 evaluation decodes WIC's own gold tokens, so this is WIC's tokenisation and not ours, but any attached punctuation causes the same problem. 13 test tokens look like this and 8 are wrong.

**Case 8: domain shift (GPAC 14, position 1).** `እኔ አላወቅሁም ፣ እመቤቴ ፡ ፡ ግን እዚህ ቤት ውስጥ …` Gold PRON, predicted VP for **እኔ** ("I"). WIC is news text: እኔ, እኛ, እዚህ, እንዲህ, ብዬ, ታዲያ and እኮ never occur in training, yet they are among the 30 most frequent unknown tokens in GPAC (እኔ 11, እኛ 7, እዚህ 6, እንዲህ 6, ብዬ 6, ታዲያ 5, እኮ 5). The sentence reads like dialogue. Pronouns and particles of spoken or narrative text get the class `<UNK:እ_>`, which looks like a verb or noun prefix.

**Case 9: spelling variants (GPAC 333 position 2, GPAC 141 position 21).** **ዓመትም** (gold NC, predicted N) and **መሠረት** (gold N, predicted VN). WIC writes አመት (391 training tokens) and መሰረት (227); GPAC uses ዓ and ሠ for the same words, so the tagger sees unknown strings. The same happens with ሕዝብ (16 unknown tokens in GPAC, WIC has ህዝብ 172 times), ዓመት (8), መንግሥት (10; መንግስት 306), ሥራ (7; ስራ 440), and ነዉ (6; ነው 548). These five spellings alone account for 47 of the tokens in the list of the 30 most frequent unknown tokens. It is a domain effect (different spelling conventions) and a preprocessing effect (Task 1 applied no normalisation, rule R7).

**Case 10: tokenisation in GPAC (GPAC 45 position 27).** `… ለልመና መቼ ያፍራሉ?` Gold V, predicted VREL for **ያፍራሉ?**. The tokeniser (rule R1) does not split `?`. The word is unknown, and because its last character is `?` its class is `<UNK:ያ_>`, so the verb ending is lost. The same affects **የሳመሽ?** (GPAC 14), **የታለ?** (GPAC 309) and **ይተዋሉ?** (GPAC 360): four of the 125 errors, and ነው? (8) and ይሆን? (6) are among the most frequent unknown tokens in all of GPAC. Also, 7 of 517 manually tagged tokens (1.4%) were glued across a full stop, such as `ይረሳል።ቃልን`, and had to be skipped.

**Case 11: rare tag in GPAC (GPAC 367 position 2).** `ወይንም ሁሉንም ላንችልም` Gold PRONC, predicted ADJ for **ሁሉንም**. PRONC has 55 training tokens. For this form WIC has ADJ 5, PRON 2, ADJC 1 and PRONC 3.

**Case 12: the old full stop (GPAC 14 position 5).** The sentence contains the pair `፡ ፡` three times (six tokens), because the source writes ፡፡ and R1 splits the two characters. WIC has a single ። as its sentence end. The first ፡ follows a noun and the HMM tags it V (gold PUNC); the other five are correct. Small, but it shows that GPAC punctuation habits differ from WIC.

## 3. Effect of smoothing (Task 2 results)

Validation accuracy with the chosen setup (`classes`, k = 1): α = 1: 82.19%, α = 0.1: 85.16%, **α = 0.01: 85.33%**, α = 0.001: 85.25%. With one `<UNK>` symbol it is 75.95%, 78.72%, 78.90% for α = 1, 0.1, 0.01. Smaller α is better because 12,489 emission symbols (12,122 words and 367 classes) share the +α mass of every tag. `Output/smoothing_mass.csv` gives the share of a tag's emission probability that comes from smoothing: for N (56,320 tokens) it is 18% at α = 1 and 0.2% at α = 0.01; for VC (141 tokens) it is 99% and 47%; for NUMC (21 tokens) 99.8% and 86%. At α = 1 the emission rows of rare tags become almost uniform, so they lose to frequent tags everywhere; even at α = 0.01 about half of the mass of the rarest tags is smoothing, which is a second reason why Case 6 and Case 11 fail. Task 2 tuned one α for π, A and B together, so the effect on A alone is not separated here.

## 4. Summary of causes

| Cause | Evidence |
|---|---|
| 1 Ambiguous words | Cases 1, 2; ADJ → N 148 errors; ነው |
| 2 Unknown words / morphology | 44.5% of WIC errors, 79.2% of GPAC errors on unknown words; Cases 4, 5 |
| 3 Domain shift | Unknown share 18.4% → 46.7%; accuracy 85.9% → 75.5%; Cases 8, 9 |
| 4 Rare tags | 28.5% accuracy on 1% of tokens; Cases 6, 11 |
| 5 First-order limit | VP ↔ VREL 233 errors; Case 3 |
| 6 Tokenisation / preprocessing | Cases 7, 9, 10, 12; 1.4% of GPAC tokens unusable |
| 7 Smoothing | α results and smoothing mass in section 3 |

## 5. Improvement suggestions

1. **Normalise before tagging (cheap, GPAC).** Map ሐ/ኀ → ሀ, ሠ → ሰ, ዐ/ዓ → አ and split `?` as a punctuation token (also at the edge of a word). `Output/gpac_spelling_rescue.json` measures it on all 500 sentences: removing a trailing `?` makes 22 unknown tokens known and spelling normalisation 206, 228 in total (6.1% of the 3,742 unknown tokens), which lowers the unknown share from 46.7% to 43.8%. It is cheap and worth doing, but it is not the main fix: most GPAC unknown words are genuinely new vocabulary and inflected forms (Case 8, Case 4), so items 2 to 5 matter more.
2. **Keep emissions for words seen once.** Task 5 found that treating words seen once as unknown costs accuracy (65.4% for the HMM against 78.0% for the baseline on those tokens). Use `<UNK>` classes only for words never seen.
3. **Suffix and prefix unknown-word model.** Estimate P(tag | last 2 or 3 letters) and P(tag | first letter) separately from words seen once, instead of one class from the first and last letter. This targets VP/NP/VREL/NC confusions.
4. **Second-order HMM** (tag trigrams) with interpolation, or a discriminative tagger (CRF, BiLSTM-CRF) with features such as the next word and the clause-final verb; this addresses Case 3.
5. **Morphological segmentation.** Split the prefixes (በ, ለ, ከ, የ) and suffixes (-ና, -ም) and predict the stem's tag plus the affixes. It would also shrink the tagset, since NP, VP, NC and the C and P variants are mostly "tag + affix".
6. **Check the WIC labels.** A second annotator on ነው, ምክትል and the VP/VREL split would show how much of the error is label noise.
7. **Adapt to GPAC.** Tag and correct some GPAC sentences and add them to training, so that pronouns and spoken-style particles are known.
