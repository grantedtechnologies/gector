"""Score a passage: grade estimate, band check, and offender lists.

Usage:
  python -m reading_level.score path/to/passage.txt
  python -m reading_level.score path/to/passage.txt 6
"""

from __future__ import annotations

import argparse
import os
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .sentences import (
    find_long_sentences,
    find_short_sentences,
    mean_sentence_length,
    split_sentences,
)
from .word_frequency import (
    find_easy_words,
    find_hard_words,
    mean_log_freq,
    tokenize_words,
    vocab_for_level,
)

PACKAGE_DIR = Path(__file__).resolve().parent
DATA_DIR = PACKAGE_DIR / "data"
FREQUENCY_TABLE_PATH = DATA_DIR / "frequency_table.json.gz"
FIXTURES_DIR = DATA_DIR / "fixtures"

MIN_RELIABLE_WORDS = 50

# Old direct-grade coefficients (kept for reference):
# GRADE_COEF_WORD_FREQ = -2.60
# GRADE_COEF_SENTENCE_LENGTH = 0.50
# GRADE_INTERCEPT = 4.46
#
# predicted_lexile = LEXILE_INTERCEPT
#                  + LEXILE_COEF_WORD_FREQ * mean_log_word_freq
#                  + LEXILE_COEF_SENTENCE_LENGTH * mean_sentence_length
# grade = lexile_to_grade(predicted_lexile)
#
# Fitted by `python -m reading_level.calibrate` on TMSFA Lexile practice passages.
LEXILE_INTERCEPT = 1265.026208
LEXILE_COEF_WORD_FREQ = -493.741986
LEXILE_COEF_SENTENCE_LENGTH = 43.065252

GRADE_FLOOR = 0.0
GRADE_CEILING = 13.0

# MetaMetrics college-and-career "stretch" Lexile ranges → (grade, midpoint).
# Grade 11 & 12 share one band; we place that midpoint at grade 11.5.
_LEXILE_STRETCH_RANGES = (
    (0.0, -40, 230),
    (1.0, 190, 530),
    (2.0, 420, 650),
    (3.0, 520, 820),
    (4.0, 740, 940),
    (5.0, 830, 1010),
    (6.0, 925, 1070),
    (7.0, 970, 1120),
    (8.0, 1010, 1185),
    (9.0, 1050, 1260),
    (10.0, 1080, 1335),
    (11.5, 1185, 1385),
)
# (grade, midpoint Lexile). Grade 12 is pinned to the top of the 11/12 stretch
# band so values above the 11.5 midpoint can still reach 12 before clamping.
LEXILE_GRADE_POINTS: tuple[tuple[float, float], ...] = tuple(
    [(grade, (low + high) / 2.0) for grade, low, high in _LEXILE_STRETCH_RANGES]
    + [(12.0, 1385.0)]
)

BAND_DEFINITIONS = (
    ("grade_k", "Kindergarten", 0.0),
    ("grade_1", "Grade 1", 1.0),
    ("grade_2", "Grade 2", 2.0),
    ("grade_3", "Grade 3", 3.0),
    ("grade_4", "Grade 4", 4.0),
    ("grade_5", "Grade 5", 5.0),
    ("grade_6", "Grade 6", 6.0),
    ("grade_7", "Grade 7", 7.0),
    ("grade_8", "Grade 8", 8.0),
    ("grade_9", "Grade 9", 9.0),
    ("grade_10", "Grade 10", 10.0),
    ("grade_11", "Grade 11", 11.0),
    ("grade_12", "Grade 12", 12.0),
)
BAND_HALF_WIDTH = 0.5


@dataclass(frozen=True)
class Band:
    label: str
    display: str
    low: float
    high: float

    @property
    def center(self) -> float:
        return (self.low + self.high) / 2.0


def _build_bands() -> tuple[Band, ...]:
    return tuple(
        Band(
            label=label,
            display=display,
            low=grade - BAND_HALF_WIDTH,
            high=grade + BAND_HALF_WIDTH,
        )
        for label, display, grade in BAND_DEFINITIONS
    )


BANDS: tuple[Band, ...] = _build_bands()
_BY_LABEL = {band.label: band for band in BANDS}
_WORD_ALIASES = {
    "k": "grade_k",
    "kindergarten": "grade_k",
    "kg": "grade_k",
}


def target_band(grade_level: int | str) -> Band:
    if isinstance(grade_level, bool):
        raise ValueError(f"Invalid grade level: {grade_level!r}")

    if isinstance(grade_level, (int, float)):
        numeric = float(grade_level)
    else:
        raw = str(grade_level).strip().lower()
        if not raw:
            raise ValueError("Grade level is required")
        alias = _WORD_ALIASES.get(raw)
        if alias:
            return _BY_LABEL[alias]
        if raw in _BY_LABEL:
            return _BY_LABEL[raw]
        match = re.match(r"^(\d+)", raw)
        if not match:
            raise ValueError(f"Invalid grade level: {grade_level!r}")
        numeric = float(match.group(1))

    for band in BANDS:
        if abs(band.center - numeric) < 1e-9:
            return band
    raise ValueError(f"Grade level out of supported range: {grade_level!r}")


def in_band(score, band: Band) -> bool:
    return band.low <= score.estimated_grade <= band.high


def widen(band: Band, tolerance: float) -> Band:
    return Band(
        label=band.label,
        display=band.display,
        low=band.low - tolerance,
        high=band.high + tolerance,
    )


def lexile_to_grade(lexile: float) -> float:
    # Piecewise-linear through stretch midpoints; clamp below K and above 12.
    points = LEXILE_GRADE_POINTS  # (grade, lexile), grade ascending
    if lexile <= points[0][1]:
        return 0.0
    if lexile >= points[-1][1]:
        return 12.0
    for i in range(1, len(points)):
        g0, x0 = points[i - 1]
        g1, x1 = points[i]
        if lexile <= x1:
            if x1 == x0:
                return float(g1)
            t = (lexile - x0) / (x1 - x0)
            return float(g0 + t * (g1 - g0))
    return 12.0


def grade_to_lexile(grade: float) -> float:
    # Inverse of lexile_to_grade (same polyline).
    points = LEXILE_GRADE_POINTS
    if grade <= points[0][0]:
        return float(points[0][1])
    if grade >= points[-1][0]:
        return float(points[-1][1])
    for i in range(1, len(points)):
        g0, x0 = points[i - 1]
        g1, x1 = points[i]
        if grade <= g1:
            if g1 == g0:
                return float(x1)
            t = (grade - g0) / (g1 - g0)
            return float(x0 + t * (x1 - x0))
    return float(points[-1][1])


@dataclass(frozen=True)
class ReadingLevelScore:
    estimated_grade: float
    confidence: str  # "high" or "low"
    mean_log_word_freq: float
    mean_sentence_length: float
    word_count: int
    sentence_count: int
    predicted_lexile: float


def predict_lexile(mean_lf: float, mean_sl: float) -> float:
    # Shared linear Lexile model used by estimate_grade and swap.py.
    return (
        LEXILE_INTERCEPT
        + LEXILE_COEF_WORD_FREQ * mean_lf
        + LEXILE_COEF_SENTENCE_LENGTH * mean_sl
    )


def estimate_grade(text: str, mean_sl: float | None = None) -> ReadingLevelScore:
    """Lexile from mean log-freq + mean sentence length, then map to grade.

    Pass mean_sl to freeze sentence length (swap.py stop rule).
    """
    tokens = tokenize_words(text)
    sents = split_sentences(text)
    mean_lf = mean_log_freq(tokens)
    if mean_sl is None:
        mean_sl = mean_sentence_length(text)

    predicted = predict_lexile(mean_lf, mean_sl)
    grade = lexile_to_grade(predicted)
    grade = max(GRADE_FLOOR, min(GRADE_CEILING, grade))
    confidence = "high" if len(tokens) >= MIN_RELIABLE_WORDS else "low"

    return ReadingLevelScore(
        estimated_grade=round(grade, 2),
        confidence=confidence,
        mean_log_word_freq=round(mean_lf, 3),
        mean_sentence_length=round(mean_sl, 2),
        word_count=len(tokens),
        sentence_count=len(sents),
        predicted_lexile=round(predicted, 1),
    )


score_text = estimate_grade


def estimate_grade_adjusted(
    text: str,
    target_grade: int | float,
    mean_sl: float | None = None,
) -> ReadingLevelScore:
    """Same formula as estimate_grade, but domain nouns are left out of mean_lf.

    Domain nouns still count toward sentence length and word_count.
    Adjusted score is internal until the worksheet glossary exists.
    Teachers see the raw score.
    """
    from wordtable.domain_nouns import domain_noun_word_set

    tokens = tokenize_words(text)
    sents = split_sentences(text)
    exclude = domain_noun_word_set(text, target_grade)
    mean_lf = mean_log_freq(tokens, exclude=exclude)
    if mean_sl is None:
        mean_sl = mean_sentence_length(text)

    predicted = predict_lexile(mean_lf, mean_sl)
    grade = lexile_to_grade(predicted)
    grade = max(GRADE_FLOOR, min(GRADE_CEILING, grade))
    confidence = "high" if len(tokens) >= MIN_RELIABLE_WORDS else "low"

    return ReadingLevelScore(
        estimated_grade=round(grade, 2),
        confidence=confidence,
        mean_log_word_freq=round(mean_lf, 3),
        mean_sentence_length=round(mean_sl, 2),
        word_count=len(tokens),
        sentence_count=len(sents),
        predicted_lexile=round(predicted, 1),
    )


def use_domain_adjusted_score() -> bool:
    """Planning / stop rules use the adjusted score unless the env var is off."""
    raw = (os.getenv("USE_DOMAIN_ADJUSTED_SCORE") or "true").strip().lower()
    return raw not in ("0", "false", "no")


def planning_score(
    text: str,
    target_grade: int | float,
    mean_sl: float | None = None,
) -> ReadingLevelScore:
    """Score the adjuster uses for planning. Teachers still see estimate_grade."""
    if use_domain_adjusted_score():
        return estimate_grade_adjusted(text, target_grade, mean_sl=mean_sl)
    return estimate_grade(text, mean_sl=mean_sl)


def analyze_passage(
    text: str,
    target_grade: int | float | str,
) -> dict[str, Any]:
    """Full report for the rewriter: score, band, offenders, level vocab."""
    band = target_band(target_grade)
    score = estimate_grade(text)
    return {
        "estimated_grade": score.estimated_grade,
        "confidence": score.confidence,
        "mean_log_word_freq": score.mean_log_word_freq,
        "mean_sentence_length": score.mean_sentence_length,
        "predicted_lexile": score.predicted_lexile,
        "word_count": score.word_count,
        "sentence_count": score.sentence_count,
        "target_band": band.display,
        "target_band_label": band.label,
        "target_low": band.low,
        "target_high": band.high,
        "in_band": in_band(score, band),
        "below_target": score.estimated_grade < band.low,
        "too_hard": {
            "words": find_hard_words(text, band.center),
            "sentences": find_long_sentences(text, band.center),
        },
        "too_easy": {
            "words": find_easy_words(text, band.center),
            "sentences": find_short_sentences(text, band.center),
        },
        "level_vocab": vocab_for_level(band.center),
        "score": score,
        "band": band,
    }


def report_as_json(report: dict[str, Any]) -> dict[str, Any]:
    skip = {"score", "band"}
    return {k: v for k, v in report.items() if k not in skip}


def _print_score(score: ReadingLevelScore) -> None:
    print(f"estimated_grade:      {score.estimated_grade}")
    print(f"predicted_lexile:     {score.predicted_lexile}")
    print(f"confidence:           {score.confidence}")
    print(f"mean_log_word_freq:   {score.mean_log_word_freq}")
    print(f"mean_sentence_length: {score.mean_sentence_length}")
    print(f"word_count:           {score.word_count}")
    print(f"sentence_count:       {score.sentence_count}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Score a passage text file for reading level.",
    )
    parser.add_argument("passage_file", help="Path to the passage text file")
    parser.add_argument(
        "target_grade",
        nargs="?",
        default=None,
        help="Optional target grade (shows band check + hard/easy offenders)",
    )
    args = parser.parse_args(argv)

    path = Path(args.passage_file)
    if not path.is_file():
        print(f"File not found: {path}", file=sys.stderr)
        return 1

    text = path.read_text(encoding="utf-8").strip()
    if not text:
        print(f"File is empty: {path}", file=sys.stderr)
        return 1

    if args.target_grade is None:
        _print_score(estimate_grade(text))
        return 0

    report = analyze_passage(text, args.target_grade)
    _print_score(report["score"])
    print(f"target_band:          {report['target_band']} ({report['target_low']:g}–{report['target_high']:g})")
    print(f"in_band:              {report['in_band']}")
    print(f"below_target:         {report['below_target']}")

    hard_words = report["too_hard"]["words"]
    hard_sents = report["too_hard"]["sentences"]
    easy_words = report["too_easy"]["words"]
    easy_sents = report["too_easy"]["sentences"]
    hard_labels = [w["word"] for w in hard_words[:20]]
    easy_labels = [w["word"] for w in easy_words[:20]]
    print(f"hard_words ({len(hard_words)}):    {', '.join(hard_labels) or '(none)'}")
    if len(hard_words) > 20:
        print(f"  … and {len(hard_words) - 20} more")
    print(f"long_sentences:       {len(hard_sents)}")
    print(f"easy_words ({len(easy_words)}):    {', '.join(easy_labels) or '(none)'}")
    if len(easy_words) > 20:
        print(f"  … and {len(easy_words) - 20} more")
    print(f"short_sentences:      {len(easy_sents)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
