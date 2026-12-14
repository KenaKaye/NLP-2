"""Task 3: first-principles Viterbi decoding for the Task 2 Amharic HMM.

Run from the repository root:
    python3 "Task 3/viterbi.py"

The script loads Task 2's saved probability arrays, decodes validation
sentences, and writes the worked examples and demonstrations to task3_report.md.
"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
TASK2 = ROOT / "Task 2"
sys.path.insert(0, str(TASK2))

from word_lookup import load_model  # noqa: E402


def read_sentences(path):
    """Read UTF-8 TSV rows into ordered lists of (word, tag) pairs."""
    sentences = []
    previous_id = None
    with Path(path).open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream, delimiter="\t"):
            if row["sentence_id"] != previous_id:
                sentences.append([])
                previous_id = row["sentence_id"]
            sentences[-1].append((row["word"], row["tag"]))
    return sentences


def initialization(observations, log_pi, log_B):
    """Initialize Viterbi scores and backpointers for a non-empty sentence."""
    if len(observations) == 0:
        raise ValueError("Viterbi requires at least one observation")
    n_states = len(log_pi)
    if log_B.shape[0] != n_states:
        raise ValueError("log_pi and log_B must have the same number of states")
    scores = np.full((len(observations), n_states), -np.inf, dtype=float)
    backpointers = np.full((len(observations), n_states), -1, dtype=np.int64)
    scores[0] = log_pi + log_B[:, observations[0]]
    return scores, backpointers


def recursion(observations, log_A, log_B, scores, backpointers):
    """Fill Viterbi scores and best-previous-state backpointers."""
    for position in range(1, len(observations)):
        candidates = scores[position - 1, :, None] + log_A
        backpointers[position] = np.argmax(candidates, axis=0)
        scores[position] = (
            np.max(candidates, axis=0) + log_B[:, observations[position]]
        )
    return scores, backpointers


def termination(scores):
    """Return the best final state and its complete log probability."""
    final_state = int(np.argmax(scores[-1]))
    return final_state, float(scores[-1, final_state])


def backtracking(backpointers, final_state):
    """Recover the best state sequence from the stored backpointers."""
    path = [final_state]
    for position in range(len(backpointers) - 1, 0, -1):
        path.append(int(backpointers[position, path[-1]]))
    path.reverse()
    return path


def viterbi(observations, log_pi, log_A, log_B):
    """Decode observations using log-space dynamic programming."""
    scores, backpointers = initialization(observations, log_pi, log_B)
    scores, backpointers = recursion(
        observations, log_A, log_B, scores, backpointers
    )
    final_state, best_log_score = termination(scores)
    path = backtracking(backpointers, final_state)
    return path, best_log_score, scores, backpointers


def markdown_table(headers, rows):
    """Render a sequence of values as a Markdown table."""
    lines = [
        "| " + " | ".join(str(item) for item in headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    lines.extend(
        "| " + " | ".join(str(item) for item in row) + " |" for row in rows
    )
    return "\n".join(lines)


def number(value):
    return f"{float(value):.6g}"


def pick_examples(sentences, lookup):
    """Pick two known-only and one unknown-containing validation sentence."""
    candidates = []
    for index, sentence in enumerate(sentences):
        words = [word for word, _ in sentence]
        if len(words) >= 3:
            has_unknown = any(not lookup.is_known(word) for word in words)
            candidates.append((len(words), index, sentence, has_unknown))
    candidates.sort(key=lambda item: (item[0], item[1]))
    unknown = next((item for item in candidates if item[3]), None)
    known = [item for item in candidates if not item[3]]
    selected = known[:2]
    if unknown is not None:
        selected.append(unknown)
    if len(selected) < 3:
        selected.extend(
            item for item in candidates if item not in selected
        )
    if len(selected) < 3:
        raise ValueError("Need at least three validation sentences of 3+ tokens")
    return selected[:3]


def pick_worked_examples(sentences, lookup):
    """Select exactly three training sentences of 3–4 words."""
    candidates = [
        (index, sentence)
        for index, sentence in enumerate(sentences)
        if len(sentence) in (3, 4)
    ]
    unknown = [
        item for item in candidates
        if any(not lookup.is_known(word) for word, _ in item[1])
    ]
    known = [
        item for item in candidates
        if not any(not lookup.is_known(word) for word, _ in item[1])
    ]
    if len(unknown) < 1:
        raise ValueError("Need at least one 3–4 word training sentence with an unknown word")
    selected = known[:2] + unknown[:1]
    if len(selected) != 3:
        raise ValueError("Need exactly three 3–4 word training sentences")
    return sorted(selected, key=lambda item: item[0])


def format_tagged_sentence(sentence, lookup, path, tags):
    rows = []
    for (word, _), tag_id in zip(sentence, path):
        known = lookup.is_known(word)
        rows.append([
            f"**{word}**" if not known else word,
            lookup.symbol(word),
            "known" if known else "unknown",
            tags[tag_id],
        ])
    return markdown_table(["Word", "HMM symbol", "Vocabulary", "Predicted tag"], rows)


def work_example(example_number, source_name, sentence_index, sentence,
                 lookup, tags, log_pi, log_A, log_B):
    """Create one exact, position-by-position Viterbi trace."""
    words = [word for word, _ in sentence]
    observations = [lookup.index(word) for word in words]
    path, best_score, scores, backpointers = viterbi(
        observations, log_pi, log_A, log_B
    )
    tag_count = len(tags)

    pi_rows = [
        [tag, number(np.exp(log_pi[state])), number(log_pi[state])]
        for state, tag in enumerate(tags)
    ]
    transition_rows = [
        [tags[i]] + [number(np.exp(log_A[i, j])) for j in range(tag_count)]
        for i in range(tag_count)
    ]
    emission_rows = [
        [tag] + [
            number(np.exp(log_B[state, obs])) for obs in observations
        ]
        for state, tag in enumerate(tags)
    ]
    score_rows = [
        [tag] + [number(value) for value in scores[:, state]]
        for state, tag in enumerate(tags)
    ]
    pointer_rows = [
        [tag] + [
            "—" if position == 0 else tags[int(backpointers[position, state])]
            for position in range(len(words))
        ]
        for state, tag in enumerate(tags)
    ]
    chosen_rows = [
        [
            position + 1,
            word,
            tags[path[position]],
            "—" if position == 0 else tags[path[position - 1]],
            number(np.exp(log_B[path[position], observations[position]])),
            number(scores[position, path[position]]),
        ]
        for position, word in enumerate(words)
    ]

    sections = [
        f"### Worked example {example_number}: {source_name} sentence {sentence_index + 1}",
        "",
        f"**Words:** {' '.join(words)}",
        "",
        "**Mapped HMM symbols:**",
        "",
        markdown_table(
            ["Position", "Surface word", "HMM symbol", "Unknown?"],
            [
                [
                    position + 1,
                    f"**{word}**" if not lookup.is_known(word) else word,
                    lookup.symbol(word),
                    "yes" if not lookup.is_known(word) else "no",
                ]
                for position, (word, _) in enumerate(sentence)
            ],
        ),
        "",
        "**Initial probabilities π(t)** (all states):",
        "",
        markdown_table(["Tag", "π(t)", "log π(t)"], pi_rows),
        "",
        "**Transition matrix A(t′, t)** (rows are previous tags; columns are current tags):",
        "",
        markdown_table(["t′ \\\\ t"] + tags, transition_rows),
        "",
        f"**Emission probabilities B(t, wᵢ)** for the {len(words)} observed words:",
        "",
        markdown_table(["Tag"] + words, emission_rows),
        "",
        "**Viterbi log-score matrix Vᵢ(t)** (rows are tags; columns are positions):",
        "",
        markdown_table(["Tag"] + [f"V{pos + 1}" for pos in range(len(words))], score_rows),
        "",
        "**Backpointer matrix** (entry is the best previous tag; first position has no predecessor):",
        "",
        markdown_table(["Current tag"] + [f"Position {pos + 1}" for pos in range(len(words))], pointer_rows),
        "",
        "**Recursion steps:**",
        "",
    ]

    sections.extend([
        "**Initialization i = 1:**",
        "",
        "For every current tag t:",
        "`V₁(t) = log π(t) + log B(t, w₁)`.",
        "",
        markdown_table(
            ["Tag t", "log π(t)", "log B(t,w₁)", "V₁(t)"],
            [
                [
                    tags[state],
                    number(log_pi[state]),
                    number(log_B[state, observations[0]]),
                    number(scores[0, state]),
                ]
                for state in range(tag_count)
            ],
        ),
    ])

    for position in range(1, len(words)):
        recursion_rows = []
        for state in range(tag_count):
            predecessor = int(backpointers[position, state])
            candidate_score = (
                scores[position - 1, predecessor]
                + log_A[predecessor, state]
            )
            recursion_rows.append([
                tags[state],
                tags[predecessor],
                number(scores[position - 1, predecessor]),
                number(log_A[predecessor, state]),
                number(candidate_score),
                number(log_B[state, observations[position]]),
                number(scores[position, state]),
            ])
        sections.extend([
            "",
            f"**Recursion i = {position + 1} ({words[position]}):**",
            "",
            "`Vᵢ(t) = maxₜ′[Vᵢ₋₁(t′) + log A(t′,t)] + log B(t,wᵢ)`.",
            "",
            markdown_table(
                [
                    "Tag t",
                    "Best t′",
                    "Vᵢ₋₁(t′)",
                    "log A(t′,t)",
                    "Vᵢ₋₁+log A",
                    "log B(t,wᵢ)",
                    "Vᵢ(t)",
                ],
                recursion_rows,
            ),
        ])

    sections.extend([
        "",
        "**Chosen path at each position:**",
        "",
        markdown_table(
            ["Position", "Word", "Chosen tag", "Backpointer", "Chosen B(t,w)", "Vᵢ(t)"],
            chosen_rows,
        ),
        "",
        f"**Termination:** argmax at position {len(words)} is **{tags[path[-1]]}**, "
        f"with log score **{number(best_score)}**.",
        "",
        f"**Backtrack:** {' → '.join(tags[state] for state in reversed(path))} "
        f"(right-to-left), yielding **{' '.join(tags[state] for state in path)}**.",
    ])
    return "\n".join(sections)


def build_report(data_dir, output_path):
    pi, A, B, tags, lookup = load_model()
    log_pi, log_A, log_B = np.log(pi), np.log(A), np.log(B)
    train = read_sentences(data_dir / "train.tsv")
    validation = read_sentences(data_dir / "validation.tsv")
    examples = pick_examples(validation, lookup)
    worked_examples = pick_worked_examples(train, lookup)

    sections = [
        "# Task 3: Viterbi decoding in log space",
        "",
        "This continues Task 1's UTF-8 WIC sentence data and Task 2's saved HMM. "
        "The decoder is implemented here from scratch; NumPy is used for arrays "
        "and maxima only. No HMM or tagging library is used.",
        "",
        "The loaded model is Task 2's selected unknown-word-class model "
        "(α = 0.01, k = 1). Its tag order and word-to-symbol mapping come from "
        "`Task 2/Output/hmm_meta.json` and `Task 2/word_lookup.py`.",
        "",
        "## Decoder structure",
        "",
        "1. **Initialization:** V₁(t) = log π(t) + log B(t, w₁); allocate "
        "backpointers with no predecessor in the first position.",
        "2. **Recursion:** Vᵢ(t) = maxₜ′[Vᵢ₋₁(t′) + log A(t′, t)] + "
        "log B(t, wᵢ); save the maximizing t′ for every position and state.",
        "3. **Termination:** select argmaxₜ Vₙ(t). Its score is the best path's "
        "log probability.",
        "4. **Backtracking:** follow saved predecessors from the final state "
        "back to the first token, then reverse the result.",
        "",
        "All input tokens are mapped with Task 2's `Lookup`: known words retain "
        "their vocabulary column; unseen words are mapped to the first available "
        "shape/digit class (or `<UNK>`). Unknown surface words are bolded below.",
        "",
        "## Tagged Amharic sentences",
        "",
        "These are validation sentences decoded by the saved model; bold words "
        "are outside the Task 2 known-word vocabulary.",
        "",
    ]

    for number_in_report, (length, index, sentence, has_unknown) in enumerate(examples, 1):
        words = [word for word, _ in sentence]
        observations = [lookup.index(word) for word in words]
        path, score, _, _ = viterbi(observations, log_pi, log_A, log_B)
        sections.extend([
            f"### Example {number_in_report} (validation sentence {index + 1}, "
            f"{length} tokens; unknown present: {'yes' if has_unknown else 'no'})",
            "",
            format_tagged_sentence(sentence, lookup, path, tags),
            "",
            f"Best-path log score: `{number(score)}`.",
            "",
        ])

    sections.extend([
        "## Worked trace",
        "",
        "The following three worked examples use only 3–4 word training sentences. "
        "Exactly one example contains an unknown word. For every worked example, "
        "the initialization and each recursion position are shown for all 31 tags, "
        "followed by termination and backtracking.",
        "",
    ])

    for worked_number, (sentence_index, sentence) in enumerate(worked_examples, 1):
        sections.extend([
            work_example(
                worked_number, "training", sentence_index, sentence,
                lookup, tags, log_pi, log_A, log_B
            ),
            "",
        ])

    sections.extend([
        "## Long-sentence underflow demonstration",
        "",
    ])

    long_index, long_sentence = max(
        enumerate(validation), key=lambda item: len(item[1])
    )
    source_words = [word for word, _ in long_sentence]
    body = source_words[:-1] if source_words[-1] in {"።", "!"} else source_words
    terminator = source_words[-1] if len(body) != len(source_words) else None
    repeats = 3
    while True:
        long_words = body * repeats
        if terminator is not None:
            long_words.append(terminator)
        long_observations = [lookup.index(word) for word in long_words]
        long_path, long_log_score, _, _ = viterbi(
            long_observations, log_pi, log_A, log_B
        )
        raw_product = float(
            pi[long_path[0]] * B[long_path[0], long_observations[0]]
        )
        for position in range(1, len(long_words)):
            raw_product *= float(
                A[long_path[position - 1], long_path[position]]
                * B[long_path[position], long_observations[position]]
            )
        if raw_product == 0.0:
            break
        repeats += 1
        if repeats > 100:
            raise RuntimeError("The underflow stress input did not underflow")
    sections.extend([
        f"Starting from the longest validation sentence ({len(source_words)} "
        f"tokens; sentence {long_index + 1}), repeat its non-final tokens "
        f"{repeats} times and keep one final terminator to form a "
        f"{len(long_words)}-token numeric stress input. This constructed input "
        "is only for demonstrating underflow, not a corpus evaluation example. "
        "Multiply the initial, transition, and emission probabilities along "
        "its best path in ordinary float64 arithmetic:",
        "",
        markdown_table(
            ["Raw best-path probability product", "Best-path log score"],
            [[f"`{raw_product:.1f}`" if raw_product == 0.0 else f"`{raw_product:.6e}`",
              f"`{long_log_score:.6f}`"]],
        ),
        "",
        f"Source validation sentence: {' '.join(source_words)}",
        "",
        "The raw product rounds to `0.0` because it is below float64's smallest "
        "representable positive value. The log-space decoder retains the finite "
        "score and therefore avoids probability-product underflow.",
        "",
        "## Complexity",
        "",
        "For n tokens and |T| tags, the recurrence evaluates each previous/current "
        "tag pair at each position: **O(n·|T|²) time** and **O(n·|T|) memory** "
        "for the score and backpointer matrices.",
        "",
    ])

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(sections), encoding="utf-8")
    print(f"Wrote {output_path}")
    print(
        f"Decoded {len(examples)} validation examples; long-sentence demo: "
        f"{len(long_words)} tokens, raw product={raw_product:.1f}, "
        f"log score={long_log_score:.6f}"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--data",
        type=Path,
        default=ROOT / "Task 1" / "Output",
        help="folder containing Task 1 train.tsv and validation.tsv",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=HERE / "task3_report.md",
        help="Markdown report destination",
    )
    args = parser.parse_args()
    build_report(args.data, args.output)


if __name__ == "__main__":
    main()
