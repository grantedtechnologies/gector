"""Readability "flow" metrics: does the passage still read naturally?

Shared by split.py (and later swap.py / the LLM rewrite) so every edit is
judged by the same rules.

Usage (measure human-written passages to tune the thresholds):
  python -m reading_level.flow path/to/passage.txt
"""

from __future__ import annotations

import statistics
import sys
from collections import Counter
from pathlib import Path

# Same sentence splitter and word tokenizer as score.py, so "sentence" and
# "word" mean the same thing everywhere (flow mean_length == score mean SL).
from .sentences import sentence_word_counts, split_sentences
from .word_frequency import tokenize_words

# All thresholds below are starting guesses, to be tuned by running
# `python -m reading_level.flow` on human-written passages.

# Starting guess: a sentence under this many words counts as "short".
SHORT_SENTENCE_WORDS = 6
# Starting guess: sentence lengths should vary at least this much (std / mean).
MIN_LENGTH_VARIETY = 0.30
# Starting guess: at most this share of sentences can be short.
MAX_SHORT_SHARE = 0.30
# Starting guess: at most this share of sentences can start with the same word.
MAX_OPENER_SHARE = 0.30
# Starting guess: the same first word at most this many sentences in a row.
MAX_OPENER_RUN = 2
# Starting guess: at least this share of sentences should contain a connective.
MIN_CONNECTIVE_RATE = 0.20
# Starting guess: words that link ideas (their absence makes text feel choppy).
CONNECTIVES = {
    "and", "but", "so", "because", "when", "then", "after",
    "before", "while", "if", "until", "since", "yet", "or",
}

# (metric name, threshold, "min" if the value must stay >= threshold,
#  "max" if it must stay <= threshold). split_allowed checks these in order.
THRESHOLDS = (
    ("length_variety", MIN_LENGTH_VARIETY, "min"),
    ("short_share", MAX_SHORT_SHARE, "max"),
    ("opener_share", MAX_OPENER_SHARE, "max"),
    ("opener_run", MAX_OPENER_RUN, "max"),
    ("connective_rate", MIN_CONNECTIVE_RATE, "min"),
)

# ---------------------------------------------------------------------------
# 1. SENTENCE WORD COUNTS
# ---------------------------------------------------------------------------

# sentence_word_counts is imported from reading_level.sentences (one shared
# definition); it is re-exported here so callers can use flow.sentence_word_counts.


# ---------------------------------------------------------------------------
# 2. FLOW METRICS
# ---------------------------------------------------------------------------

def flow_metrics(text):
    """Measure how the passage flows. Returns a dict of metrics."""
    # Words in each sentence, split exactly like score.py does.
    sentences = [tokenize_words(s) for s in split_sentences(text)]
    counts = sentence_word_counts(text)
    n = len(counts)
    if n == 0:
        return {
            "mean_length": 0.0,
            "std_length": 0.0,
            "length_variety": 0.0,
            "short_share": 0.0,
            "opener_share": 0.0,
            "opener_run": 0,
            "connective_rate": 0.0,
            "and_starts": 0,
        }

    mean_length = sum(counts) / n
    std_length = statistics.pstdev(counts) if n > 1 else 0.0

    # Coefficient of variation (std / mean). Better than raw std because it
    # stays fair as sentences get shorter: 2 words of spread matters more in
    # 8-word sentences than in 20-word sentences.
    length_variety = std_length / mean_length if mean_length else 0.0

    short = sum(1 for c in counts if c < SHORT_SENTENCE_WORDS)

    # First word of each sentence (already lowercased by tokenize_words).
    # Sentences with no words (e.g. "...") have no opener and are left out.
    openers = [words[0] for words in sentences if words]
    most_common_count = Counter(openers).most_common(1)[0][1] if openers else 0

    # Longest streak of sentences in a row that start with the same word.
    opener_run = 1 if openers else 0
    current_run = 1
    for i in range(1, len(openers)):
        if openers[i] == openers[i - 1]:
            current_run += 1
        else:
            current_run = 1
        opener_run = max(opener_run, current_run)

    with_connective = 0
    for words in sentences:
        if any(word in CONNECTIVES for word in words):
            with_connective += 1

    return {
        "mean_length": round(mean_length, 2),
        "std_length": round(std_length, 2),
        "length_variety": round(length_variety, 3),
        "short_share": round(short / n, 3),
        "opener_share": round(most_common_count / n, 3),
        "opener_run": opener_run,
        "connective_rate": round(with_connective / n, 3),
        "and_starts": sum(1 for word in openers if word == "and"),
    }


# ---------------------------------------------------------------------------
# 3. FLOW PROBLEMS
# ---------------------------------------------------------------------------

def _passes(value, threshold, kind):
    return value >= threshold if kind == "min" else value <= threshold


def _describe(name, value, threshold, kind):
    # e.g. "length_variety 0.22 < 0.30"
    sign = "<" if kind == "min" else ">"
    return f"{name} {value:g} {sign} {threshold:g}"


def flow_problems(metrics):
    """List every threshold the passage fails, as readable strings."""
    problems = []
    for name, threshold, kind in THRESHOLDS:
        value = metrics[name]
        if not _passes(value, threshold, kind):
            problems.append(_describe(name, value, threshold, kind))
    return problems


# ---------------------------------------------------------------------------
# 4. SPLIT ALLOWED
# ---------------------------------------------------------------------------

def split_allowed(before, after):
    """Decide if an edit is allowed, given flow_metrics before and after it.

    Rule: for EVERY metric, the new value must be within its threshold OR no
    worse than before. A passage that was already choppy isn't blocked from
    every edit, but no edit can make a failing metric worse.

    Returns (True, None) or (False, reason) naming the first metric that blocks it.
    """
    for name, threshold, kind in THRESHOLDS:
        old, new = before[name], after[name]
        if _passes(new, threshold, kind):
            continue
        no_worse = new >= old if kind == "min" else new <= old
        if no_worse:
            continue
        return False, f"{_describe(name, new, threshold, kind)} (was {old:g})"
    return True, None


# ---------------------------------------------------------------------------
# 5. CLI
# ---------------------------------------------------------------------------

def main(argv=None):
    args = sys.argv[1:] if argv is None else argv
    if len(args) != 1:
        print("usage: python -m reading_level.flow path/to/passage.txt", file=sys.stderr)
        return 1

    path = Path(args[0])
    if not path.is_file():
        print(f"File not found: {path}", file=sys.stderr)
        return 1

    metrics = flow_metrics(path.read_text(encoding="utf-8"))
    for name, value in metrics.items():
        print(f"{name:<16} {value}")

    problems = flow_problems(metrics)
    print()
    print("problems:" if problems else "problems: (none)")
    for problem in problems:
        print(f"  {problem}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
