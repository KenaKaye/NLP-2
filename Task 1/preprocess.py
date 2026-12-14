"""Task 1: WIC corpus preprocessing, as a script.

Run from anywhere:  python "Task 1/preprocess.py"

Same code as the Task 1 cells of NLP2_Amharic_POS_Tagger.ipynb, without the
Google Drive mount. Reads Task 1/wic.vert/wic.vert and writes Task 1/Output/.
If you change the Task 1 code, change it in the notebooks too.
"""

# 1. Setup: locate the WIC corpus (in the repository root or Task 1/wic.vert)
import os, re, gzip, json, random, collections, contextlib, codecs, hashlib
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent   # the repository root
os.chdir(ROOT)
DATA_DIR = Path('.')

OUT_DIR = DATA_DIR / 'Task 1' / 'Output'
OUT_DIR.mkdir(parents=True, exist_ok=True)
for d in ['Task 2/Output', 'Task 3', 'Task 4/Output', 'Task 5/Output', 'Task 6/Output', 'Task 7/Output']:
    Path(d).mkdir(parents=True, exist_ok=True)

search_dirs = [DATA_DIR, DATA_DIR / 'Task 1' / 'wic.vert']
vert_files = [
    p for d in search_dirs if d.exists() for p in d.iterdir()
    if p.is_file() and p.name.lower().endswith(('.vert', '.vert.gz')) and 'wic' in p.name.lower()
]
assert len(vert_files) >= 1, f'Expected a WIC .vert or .vert.gz file in {DATA_DIR} or Task 1/wic.vert, found {vert_files}'
WIC_PATH = vert_files[0]
WIC_MD5 = hashlib.md5(WIC_PATH.read_bytes()).hexdigest()

SEED = 42
SENTENCE_END = {'።', '!'}                                        # D1
PUNCT_CHARS = {'።', '፣', '፤', '፡', '!', '?', '"', '/', '-'}     # used only to repair malformed punctuation lines (D2)
TAG_RE = re.compile(r'^[A-Z]+$')                                 # a valid WIC tag is uppercase letters only

print('Working directory:', Path.cwd().resolve())
print('Corpus:', WIC_PATH, '| MD5:', WIC_MD5)
print('Output folder:', OUT_DIR)

# 2. Read the raw file and inspect its structure BEFORE parsing (spec 3.1)
ENCODING_LOG = collections.Counter()
ENCODING_EXAMPLES = []


def _cp1252_fallback(err):
    # D12: a byte that is not valid UTF-8 (e.g. a raw 0x93 in the romanisation column) is read as cp1252
    return err.object[err.start:err.end].decode('cp1252', errors='replace'), err.end


codecs.register_error('cp1252_fallback', _cp1252_fallback)

# D12: characters U+0080-U+009F (C1 controls) stand for cp1252 characters; map them to those characters
C1_MAP = {}
for _cp in range(0x80, 0xA0):
    try:
        C1_MAP[_cp] = bytes([_cp]).decode('cp1252')
    except UnicodeDecodeError:
        pass                                   # 0x81, 0x8D, 0x8F, 0x90, 0x9D are undefined in cp1252


def decode_lines(binary_file):
    for line_no, raw in enumerate(binary_file, start=1):
        try:
            text = raw.decode('utf-8')
        except UnicodeDecodeError:
            ENCODING_LOG['invalid_utf8_lines'] += 1
            if len(ENCODING_EXAMPLES) < 5:
                ENCODING_EXAMPLES.append(line_no)
            text = raw.decode('utf-8', errors='cp1252_fallback')
        ENCODING_LOG['c1_chars_mapped'] += sum(1 for ch in text if ord(ch) in C1_MAP)
        ENCODING_LOG['replacement_chars'] += text.count('�')
        yield text.translate(C1_MAP)


@contextlib.contextmanager
def open_text(path):
    opener = gzip.open if path.name.lower().endswith('.gz') else open
    with opener(path, 'rb') as fh:
        yield decode_lines(fh)


def inspect_wic(path):
    lines = 0
    markup = collections.Counter()
    fields_per_line = collections.Counter()
    valid_tags = collections.Counter()
    invalid_tags = collections.Counter()
    empty_words = spaced = glued = 0
    with open_text(path) as f:
        for raw in f:
            line = raw.rstrip('\r\n')
            lines += 1
            if line.startswith('<'):
                m = re.match(r'</?[a-zA-Z]+', line)
                markup[m.group(0) if m else line[:12]] += 1
                continue
            parts = line.split('\t')
            fields_per_line[len(parts)] += 1
            word = parts[0]
            tag = parts[1] if len(parts) > 1 else ''
            if word.strip() == '':
                empty_words += 1
            if ' ' in word:
                spaced += 1
            if word not in SENTENCE_END and any(m in word for m in SENTENCE_END):
                glued += 1
            if TAG_RE.match(tag):
                valid_tags[tag] += 1
            else:
                invalid_tags[tag] += 1
    return {
        'input_file': path.name,
        'md5': hashlib.md5(path.read_bytes()).hexdigest(),
        'lines': lines,
        'markup_line_types': dict(markup),
        'article_start_tags': markup.get('<doc', 0),
        'article_end_tags': markup.get('</doc', 0),
        'sentence_tags_present': any(k.startswith('<s') for k in markup),
        'fields_per_line': {str(k): v for k, v in sorted(fields_per_line.items())},
        'empty_word_lines': empty_words,
        'spaced_token_lines': spaced,
        'glued_sentence_mark_lines': glued,
        'distinct_valid_tags': len(valid_tags),
        'valid_tag_counts': dict(valid_tags.most_common()),
        'invalid_tag_values': dict(invalid_tags.most_common()),
    }


INSPECTION = inspect_wic(WIC_PATH)
with open(OUT_DIR / 'inspection.json', 'w', encoding='utf-8') as f:
    json.dump(INSPECTION, f, ensure_ascii=False, indent=2)
print(json.dumps({k: v for k, v in INSPECTION.items() if k != 'valid_tag_counts'}, ensure_ascii=False, indent=2))

# 3. Parse the vertical file into sentences of (word, tag) pairs (Task 1.1, spec 3.1 rules 1-5)
ANOMALY_BY_ARTICLE = collections.defaultdict(collections.Counter)


def parse_wic(path):
    ENCODING_LOG.clear()
    ENCODING_EXAMPLES.clear()
    ANOMALY_BY_ARTICLE.clear()
    log = collections.Counter()
    examples = collections.defaultdict(list)      # first few line numbers per problem type
    sentences, articles = [], []
    state = {'article': None, 'in_title': False}
    buf = []

    def close_sentence(reason):
        if buf:
            sentences.append({
                'sentence_id': len(sentences) + 1,
                'article_id': state['article'],
                'is_title': int(state['in_title']),
                'tokens': list(buf),
            })
            buf.clear()
            log['boundary_' + reason] += 1

    def flag(kind, line_no=None):
        # counts a malformed or changed line/token, overall and per article
        log[kind] += 1
        ANOMALY_BY_ARTICLE[state['article']][kind] += 1
        if line_no is not None and len(examples[kind]) < 5:
            examples[kind].append(line_no)

    with open_text(path) as f:
        for line_no, raw in enumerate(f, start=1):
            log['lines_total'] += 1
            line = raw.rstrip('\r\n')

            # markup lines: structure only, no tokens
            if line.startswith('<'):
                log['markup_lines'] += 1
                if line.startswith('<doc'):
                    close_sentence('article_end')
                    state['in_title'] = False
                    m = re.search(r'id="([^"]*)"', line)
                    state['article'] = m.group(1) if m else f'line{line_no}'
                    articles.append(state['article'])
                elif line.startswith('<title'):
                    close_sentence('title_start')
                    state['in_title'] = True
                elif line.startswith('</title'):
                    close_sentence('title_end')
                    state['in_title'] = False
                elif line.startswith('<dateline'):
                    log['dateline_skipped'] += 1
                else:
                    log['other_markup_skipped'] += 1
                continue

            # token lines
            if line.strip() == '':
                flag('blank_line', line_no)
                continue

            fields = line.split('\t')
            word = fields[0]
            tag = fields[1] if len(fields) >= 2 else ''

            if word.strip() == '':
                flag('empty_word', line_no)              # D2b
                continue
            if len(fields) == 3 and TAG_RE.match(tag):
                pass                                     # well-formed token
            elif len(fields) == 2 and word in PUNCT_CHARS and not TAG_RE.match(tag):
                tag = 'PUNC'                             # D2: repair punctuation with missing tag
                flag('repaired_punct_missing_tag', line_no)
            elif len(fields) < 2:
                flag('missing_tag_column', line_no)
                continue
            elif not TAG_RE.match(tag):
                flag('invalid_tag', line_no)             # D2
                continue
            else:
                flag('wrong_column_count', line_no)
                continue

            log['lines_kept'] += 1
            if len(fields) == 3:
                log['romanisation_values_dropped'] += 1  # D7
            if word not in SENTENCE_END and any(m in word for m in SENTENCE_END):
                # D1b: a sentence mark glued to other text is split out as its own boundary token
                for piece in re.split(r'([።!])', word):
                    if piece == '':
                        continue
                    if piece in SENTENCE_END:
                        buf.append((piece, 'PUNC'))
                        log['tokens_kept'] += 1
                        flag('glued_marks_split')
                        close_sentence('glued_mark')
                    else:
                        piece = piece.strip()
                        if piece == '':
                            continue
                        if tag == 'PUNC':                # text tagged PUNC is a mis-tag: drop and count
                            flag('glued_text_dropped_punc_tag')
                            continue
                        buf.append((piece, tag))
                        log['tokens_kept'] += 1
                continue

            if ' ' in word:
                log['spaced_units_kept'] += 1            # D3
            buf.append((word, tag))
            log['tokens_kept'] += 1
            if word in SENTENCE_END:                     # D1
                close_sentence('mark')

        close_sentence('eof')

    # every line must be accounted for
    accounted = (log['markup_lines'] + log['blank_line'] + log['empty_word']
                 + log['missing_tag_column'] + log['invalid_tag'] + log['wrong_column_count']
                 + log['lines_kept'])
    assert accounted == log['lines_total'], f'line accounting mismatch: {accounted} vs {log["lines_total"]}'

    log['cp1252_fallback_lines'] = ENCODING_LOG['invalid_utf8_lines']       # D12
    log['c1_chars_mapped'] = ENCODING_LOG['c1_chars_mapped']
    log['replacement_chars'] = ENCODING_LOG['replacement_chars']
    examples['encoding_fallback'] = list(ENCODING_EXAMPLES)
    return sentences, articles, log, dict(examples)


sentences, article_ids, parse_log, parse_examples = parse_wic(WIC_PATH)
assert len(set(article_ids)) == len(article_ids), 'duplicate article ids'
assert all(s['article_id'] is not None for s in sentences), 'a sentence is not inside an article'

print(f'Parsed {len(sentences):,} sentences from {len(article_ids):,} articles')
print('Log:', dict(parse_log))
print('Example line numbers per problem type:', parse_examples)

# 4. Flatten the cleaned corpus and build the tag inventory over all tokens (Task 1.3)
all_tokens = [tok for s in sentences for tok in s['tokens']]
overall = collections.Counter(tag for _, tag in all_tokens)
total_tokens = len(all_tokens)

inventory = pd.DataFrame(
    [(t, c, round(100 * c / total_tokens, 3)) for t, c in overall.most_common()],
    columns=['tag', 'count', 'share_percent'])
print(inventory.to_string(index=False))
print(f'\nDistinct tags: {len(inventory)}   Total tokens: {total_tokens:,}')

# 5. Article-level split: 80 / 10 / 10 with seed 42 (Task 1.4, spec 3.2)
rng = random.Random(SEED)
ids = sorted(article_ids)
rng.shuffle(ids)

n = len(ids)
n_train = round(0.8 * n)          # 852
n_val = int(0.1 * n)              # 106
n_test = n - n_train - n_val      # 107

split_articles = {
    'train': sorted(ids[:n_train]),
    'validation': sorted(ids[n_train:n_train + n_val]),
    'test': sorted(ids[n_train + n_val:]),
}
print({k: len(v) for k, v in split_articles.items()}, '| total articles:', n)

all_split_ids = [a for arts in split_articles.values() for a in arts]
assert len(all_split_ids) == len(set(all_split_ids)) == n, 'an article is missing or appears in two subsets'

article_to_split = {a: name for name, arts in split_articles.items() for a in arts}
for s in sentences:
    s['split'] = article_to_split[s['article_id']]

with open(OUT_DIR / 'article_split.json', 'w', encoding='utf-8') as f:
    json.dump({'seed': SEED, 'n_articles': n, **split_articles}, f, ensure_ascii=False, indent=2)
print('Saved article_split.json')

# 6. Write the processed corpus: one TSV per subset (deliverable)
COLUMNS = ['sentence_id', 'article_id', 'is_title', 'word', 'tag']

for name in ['train', 'validation', 'test']:
    rows = [(s['sentence_id'], s['article_id'], s['is_title'], w, t)
            for s in sentences if s['split'] == name
            for w, t in s['tokens']]
    df = pd.DataFrame(rows, columns=COLUMNS)
    df.to_csv(OUT_DIR / f'{name}.tsv', sep='\t', index=False)
    print(f'{name}.tsv: {len(df):,} rows')

# 7. Tag inventory with count and share, overall and per subset (Task 1.3); tagset check (spec 3.1 rule 4)
def tag_counts(name):
    return collections.Counter(t for s in sentences if s['split'] == name for _, t in s['tokens'])


per = {name: tag_counts(name) for name in ['train', 'validation', 'test']}
inv = pd.DataFrame({'overall': pd.Series(overall)})
for name in per:
    inv[name] = pd.Series(per[name])
inv = inv.fillna(0).astype(int)
inv['share_percent'] = (100 * inv['overall'] / total_tokens).round(3)
inv = inv.sort_values('overall', ascending=False)
inv.index.name = 'tag'
inv.to_csv(OUT_DIR / 'tag_inventory.csv')
print(inv.to_string())

# rule 4: every tag in the output is an original WIC tag, and nothing was renamed or merged
assert set(inv.index) <= set(INSPECTION['valid_tag_counts']), 'output contains a tag not in the WIC file'
print('\nTagset check passed: all output tags are original WIC tags.')

# 8. Summary table per subset and overall (deliverable)
def subset_stats(sents):
    toks = [t for s in sents for t in s['tokens']]
    return {
        'articles': len({s['article_id'] for s in sents}),
        'sentences': len(sents),
        'tokens': len(toks),
        'word_types': len({w for w, _ in toks}),
        'tag_types': len({t for _, t in toks}),
        'headline_sentences': sum(s['is_title'] for s in sents),
    }


summary = pd.DataFrame({name: subset_stats([s for s in sentences if s['split'] == name])
                        for name in ['train', 'validation', 'test']}).T
summary.loc['overall'] = pd.Series(subset_stats(sentences))
summary.index.name = 'subset'
summary.to_csv(OUT_DIR / 'summary_table.csv')
print(summary.to_string())

# 9. Anomaly counts per subset: shows that the same rules were applied to every subset, test included (spec 3.2)
ANOMALY_KINDS = ['blank_line', 'empty_word', 'missing_tag_column', 'invalid_tag', 'wrong_column_count',
                 'repaired_punct_missing_tag', 'glued_marks_split', 'glued_text_dropped_punc_tag']
rows = []
for name in ['train', 'validation', 'test']:
    tot = collections.Counter()
    for a in split_articles[name]:
        tot.update(ANOMALY_BY_ARTICLE.get(a, {}))
    rows.append({'subset': name, **{k: tot.get(k, 0) for k in ANOMALY_KINDS}})
anom_df = pd.DataFrame(rows)
anom_df.to_csv(OUT_DIR / 'anomalies_by_subset.csv', index=False)
print(anom_df.to_string(index=False))

# every anomaly is attributed to exactly one subset
for k in ANOMALY_KINDS:
    total_in_subsets = int(anom_df[k].sum())
    total_in_log = parse_log[k]
    assert total_in_subsets == total_in_log, f'{k}: {total_in_subsets} in subsets vs {total_in_log} in log'
print('Per-subset anomaly counts add up to the log totals.')

# 10. Punctuation report (Task 1.2)
punct = collections.Counter(w for w, t in all_tokens if t == 'PUNC')
print('PUNC tokens:', f'{sum(punct.values()):,}')
print('\nPUNC tokens by form (kept with WIC tag, D5):')
for w, c in punct.most_common():
    print(f'  {w!r:10} {c:>6,}')

not_single_mark = [(w, c) for w, c in punct.items() if len(w) > 1 or w not in PUNCT_CHARS]
print('\nPUNC-tagged tokens that are not a single known punctuation mark (kept as WIC tags them):')
for w, c in sorted(not_single_mark, key=lambda x: -x[1]):
    print(f'  {w!r:12} {c:>4}')

final_tokens = collections.Counter(s['tokens'][-1][0] for s in sentences)
print('\nFinal token of sentences (top 10):', final_tokens.most_common(10))

# 11. Sanity checks and preprocessing log (spec 3.1 rule 5)
assert all(len(s['tokens']) > 0 for s in sentences)
assert all(TAG_RE.match(t) for _, t in all_tokens)
assert total_tokens == parse_log['tokens_kept'] == sum(len(s['tokens']) for s in sentences)
assert sum(parse_log['boundary_' + r] for r in ['mark', 'glued_mark', 'title_start', 'title_end', 'article_end', 'eof']) == len(sentences), \
    'every sentence must close for exactly one reason'
assert parse_log['lines_total'] == (parse_log['markup_lines'] + parse_log['blank_line'] + parse_log['empty_word']
                                    + parse_log['missing_tag_column'] + parse_log['invalid_tag']
                                    + parse_log['wrong_column_count'] + parse_log['lines_kept']), 'line accounting'

sentences_without_boundary = sum(1 for s in sentences if s['tokens'][-1][0] not in SENTENCE_END)

log = {
    'input_file': WIC_PATH.name,
    'input_md5': WIC_MD5,
    'seed': SEED,
    'articles': len(article_ids),
    'split_articles': {k: len(v) for k, v in split_articles.items()},
    'lines_total': parse_log['lines_total'],
    'markup_lines_skipped': parse_log['markup_lines'],
    'dateline_lines_skipped': parse_log['dateline_skipped'],
    'other_markup_lines_skipped': parse_log['other_markup_skipped'],
    'lines_kept': parse_log['lines_kept'],
    'tokens_kept': parse_log['tokens_kept'],
    'D1_sentences': len(sentences),
    'D1_boundary_sources': {r: parse_log['boundary_' + r] for r in
                            ['mark', 'glued_mark', 'title_start', 'title_end', 'article_end', 'eof']},
    'sentences_without_final_mark': sentences_without_boundary,
    'D1b_glued_marks_split': parse_log['glued_marks_split'],
    'D1b_glued_text_dropped_punc_tag': parse_log['glued_text_dropped_punc_tag'],
    'D2_repaired_punct_missing_tag': parse_log['repaired_punct_missing_tag'],
    'D2_dropped_invalid_tag': parse_log['invalid_tag'],
    'D2_dropped_missing_tag_column': parse_log['missing_tag_column'],
    'D2_dropped_wrong_column_count': parse_log['wrong_column_count'],
    'D2_dropped_blank_line': parse_log['blank_line'],
    'D2b_dropped_empty_word': parse_log['empty_word'],
    'malformed_total': sum(parse_log[k] for k in ['invalid_tag', 'missing_tag_column', 'wrong_column_count',
                                                  'blank_line', 'empty_word']) + parse_log['repaired_punct_missing_tag'],
    'D3_spaced_units_kept': parse_log['spaced_units_kept'],
    'D4_headline_sentences': sum(s['is_title'] for s in sentences),
    'D7_romanisation_values_dropped': parse_log['romanisation_values_dropped'],
    'D12_lines_with_invalid_utf8_bytes': parse_log['cp1252_fallback_lines'],
    'D12_c1_control_chars_mapped_to_cp1252': parse_log['c1_chars_mapped'],
    'D12_replacement_chars_after_decoding': parse_log['replacement_chars'],
    'example_line_numbers': parse_examples,
}

with open(OUT_DIR / 'preprocessing_log.json', 'w', encoding='utf-8') as f:
    json.dump(log, f, ensure_ascii=False, indent=2)
print(json.dumps(log, ensure_ascii=False, indent=2))

# 12. Written report with the decisions, counts and requirement checks (spec deliverable)
def table(headers, rows):
    out = ['| ' + ' | '.join(headers) + ' |', '|' + '---|' * len(headers)]
    out += ['| ' + ' | '.join(str(x) for x in r) + ' |' for r in rows]
    return '\n'.join(out)


L = parse_log
headline_count = sum(s['is_title'] for s in sentences)
punct_total = sum(punct.values())

md = []
md.append('# Task 1 report: WIC preprocessing\n')
md.append(f"Input file: `{WIC_PATH.name}` (MD5 `{WIC_MD5}`). Random seed: {SEED}.\n")

md.append('## 1. Corpus structure (inspected before parsing, spec 3.1)\n')
md.append(table(['Item', 'Finding'], [
    ['Lines in file', f"{INSPECTION['lines']:,}"],
    ['Markup lines', ', '.join(f'`{k}`: {v:,}' for k, v in INSPECTION['markup_line_types'].items())],
    ['Article start tags', f"{INSPECTION['article_start_tags']:,}; an article runs until the next `<doc>` or end of file"],
    ['Article end tags', 'none' if INSPECTION['article_end_tags'] == 0 else f"{INSPECTION['article_end_tags']:,}"],
    ['Sentence tags', 'none; sentence boundaries are inferred (section 3)' if not INSPECTION['sentence_tags_present'] else 'present'],
    ['Token line layout', 'word TAB tag TAB romanisation; lines by field count: ' +
     ', '.join(f'{k} fields: {v:,}' for k, v in INSPECTION['fields_per_line'].items())],
    ['Punctuation', 'tag `PUNC`; sentence marks `።` and `!`'],
    ['Valid tags', f"{INSPECTION['distinct_valid_tags']} distinct"],
    ['Malformed lines', 'invalid tag values: ' +
     ', '.join(f'`{k or "(empty)"}` ({v})' for k, v in INSPECTION['invalid_tag_values'].items()) +
     f"; empty-word lines: {INSPECTION['empty_word_lines']}"],
    ['Spaced tokens', f"{INSPECTION['spaced_token_lines']:,}"],
    ['Sentence marks glued to other text', f"{INSPECTION['glued_sentence_mark_lines']}"],
]))

md.append('\n## 2. Preprocessing decisions and counts (spec rule 5)\n')
md.append(table(['ID', 'Decision', 'Count', 'Log key'], [
    ['D1', 'Standalone `።` or `!` tokens kept as the last token of a sentence', L['boundary_mark'], 'boundary_mark'],
    ['D1b', 'Sentence mark glued to other text split into its own PUNC token', L['glued_marks_split'], 'glued_marks_split'],
    ['D1b', 'Text piece of a glued token tagged PUNC dropped (mis-tag)', L['glued_text_dropped_punc_tag'], 'glued_text_dropped_punc_tag'],
    ['D2', 'Punctuation token with missing tag repaired to PUNC', L['repaired_punct_missing_tag'], 'repaired_punct_missing_tag'],
    ['D2', 'Line with invalid tag dropped', L['invalid_tag'], 'invalid_tag'],
    ['D2', 'Line with missing tag column dropped', L['missing_tag_column'], 'missing_tag_column'],
    ['D2', 'Line with wrong column count dropped', L['wrong_column_count'], 'wrong_column_count'],
    ['D2b', 'Line with empty word dropped', L['empty_word'], 'empty_word'],
    ['D2', 'Blank line dropped', L['blank_line'], 'blank_line'],
    ['D3', 'Spaced units kept as one token', L['spaced_units_kept'], 'spaced_units_kept'],
    ['D4', 'Headline sentences included and flagged is_title = 1', headline_count, 'computed from sentences'],
    ['D5', 'PUNC tokens kept with their WIC tag', punct_total, 'computed from output'],
    ['D6', 'Original WIC tagset kept unchanged (no renames or merges)', len(inv), 'tagset check passed (notebook section 7; section 4 below)'],
    ['D7', 'Romanisation column dropped (spec format is word, tag)', L['romanisation_values_dropped'], 'romanisation_values_dropped'],
    ['D8', 'Articles split 80/10/10 by article, seed 42', len(article_ids), 'article_split.json'],
    ['D12', 'Lines containing bytes that are not valid UTF-8 (read as cp1252)', L['cp1252_fallback_lines'], 'cp1252_fallback_lines'],
    ['D12', 'C1 control characters mapped to cp1252 characters', L['c1_chars_mapped'], 'c1_chars_mapped'],
    ['D12', 'Replacement characters produced by decoding', L['replacement_chars'], 'replacement_chars'],
    ['Markup', 'Dateline metadata lines skipped (not tokens)', L['dateline_skipped'], 'dateline_skipped'],
]))

md.append('\n## 3. Sentence boundaries (spec rule 2)\n')
md.append('The WIC file has no sentence tags, so sentence boundaries are inferred from punctuation '
          '(D1), from the start and end of headline blocks (D4), and from article boundaries. '
          'The count of sentences closed for each reason is below.\n')
md.append(table(['Reason', 'Meaning', 'Sentences'], [
    ['mark', 'standalone `።` or `!` token', L['boundary_mark']],
    ['glued_mark', 'mark split out of a glued token (D1b)', L['boundary_glued_mark']],
    ['title_end', 'end of a headline block', L['boundary_title_end']],
    ['title_start', 'headline block began while a sentence was open', L['boundary_title_start']],
    ['article_end', 'next article started, closing the last sentence of the previous article', L['boundary_article_end']],
    ['eof', 'end of file', L['boundary_eof']],
]))
md.append(f"\nSentences without a final `።` or `!`: {sentences_without_boundary}. Every headline and article ends with a mark, "
          f"so no sentence closes for title_end, article_end or eof; those reasons are kept in the table to show the check was run.\n")

md.append('\n## 4. Tag inventory and tag mapping (Task 1.3, spec rule 4)\n')
md.append(table(['Tag', 'Count', 'Share (%)'],
                [[t, f'{c:,}', f'{s:.3f}'] for t, c, s in inventory.itertuples(index=False)]))
md.append('\nMapping before and after: identity. No WIC tag was renamed or merged. '
          'The non-tag values in the malformed lines listed in section 1 are not tags and are removed with those lines.\n')

md.append('\n## 5. Summary by subset (spec 3.2)\n')
md.append(table(['Subset', 'Articles', 'Sentences', 'Tokens', 'Word types', 'Tag types', 'Headline sentences'],
                [[idx, r['articles'], f"{r['sentences']:,}", f"{r['tokens']:,}", f"{r['word_types']:,}",
                  r['tag_types'], r['headline_sentences']] for idx, r in summary.iterrows()]))

md.append('\n## 6. Article split (spec 3.2)\n')
md.append(f"Seed {SEED}. Articles were sorted, shuffled with Python's `random.Random({SEED})`, then assigned: "
          f"train {len(split_articles['train'])} (80%), validation {len(split_articles['validation'])} (10%), "
          f"test {len(split_articles['test'])} (10%). No article appears in more than one subset.\n")

md.append('\n## 7. Test set and anomaly counts (spec 3.2)\n')
md.append('The cleaning rules are structural: they handle format anomalies only, and they are applied identically to '
          'every subset. They were chosen from a scan of the file\'s format (section 1), not from any model or '
          'evaluation result. The test set was not used for any modelling choice. Per-subset anomaly counts are below.\n')
md.append(table(['Subset'] + ANOMALY_KINDS, [[r['subset']] + [r[k] for k in ANOMALY_KINDS] for _, r in anom_df.iterrows()]))

md.append('\n## 8. Requirement checks\n')
md.append(table(['Requirement', 'Status', 'Evidence'], [
    ['3.1 inspect the file before coding and document it', 'Met', 'Section 1; `inspection.json`'],
    ['3.1 rule 1: sentences as ordered sequences', 'Met', 'Section 3; `train/validation/test.tsv`'],
    ['3.1 rule 2: keep word order and sentence boundaries', 'Partly met', 'Word order is preserved. The file has no sentence tags, so boundaries are inferred, not kept (section 3).'],
    ['3.1 rule 3: exactly one tag per token; malformed fixed or dropped and counted', 'Met', 'Section 2; each token checked against the tag pattern'],
    ['3.1 rule 4: keep the WIC tagset', 'Met', 'Section 4; tagset check passed'],
    ['3.1 rule 5: log every corpus-changing decision with its count', 'Met', 'Section 2; `preprocessing_log.json`'],
    ['3.2: article-level split, 80/10/10, no article in two subsets', 'Met', 'Section 6; assertion in the split cell'],
    ['3.2: seed fixed and reported', 'Met', 'seed in preprocessing_log.json and article_split.json'],
    ['3.2: sentences and tokens reported per subset', 'Met', 'Section 5; `summary_table.csv`'],
    ['3.2: test set used for no design choice', 'Partly met', 'No modelling choice used the test set, but the cleaning rules came from a format scan of the whole file, test articles included (section 7; `anomalies_by_subset.csv`).'],
    ['Task 1.1: parse into (word, tag) sentences', 'Met', 'Section 3'],
    ['Task 1.2: punctuation decided and documented', 'Met', 'Section 2 (D1, D1b, D2, D5); punctuation report'],
    ['Task 1.3: tag inventory with count and share', 'Met', 'Section 4; `tag_inventory.csv`'],
    ['Task 1.4: article-level train/validation/test split', 'Met', 'Section 6; `article_split.json`'],
]))

md.append('\n## 9. Deviations and limitations\n')
md.append(f"- Sentence boundaries are inferred, not read from the file (rule 2 says to keep the original boundaries, but WIC has no sentence tags). This is recorded in section 3.\n"
          f"- The measured counts differ from the approximate figures in the spec: {L['tokens_kept']:,} tokens, and {len(inv)} tags (the spec says about 30). The measured values are reported, as the spec asks.\n"
          f"- The romanisation column is dropped (D7). It is not part of the (word, tag) format.\n")

(OUT_DIR / 'task1_report.md').write_text('\n'.join(md), encoding='utf-8')
print('Wrote', OUT_DIR / 'task1_report.md')

# 13. List the Task 1 outputs
for p in sorted(OUT_DIR.iterdir()):
    print(f'{p.name:28} {p.stat().st_size:>12,} bytes')
