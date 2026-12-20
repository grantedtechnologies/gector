"""Extract Lexile-labeled passages and refit the score.py Lexile formula.

Usage:
  python -m reading_level.calibrate
  python -m reading_level.calibrate path/to/Practice_Passages_by_Lexile_Level.md
"""

from __future__ import annotations

import argparse
import csv
import random
import re
import sys
from pathlib import Path

import numpy as np

from .score import lexile_to_grade
from .sentences import mean_sentence_length
from .word_frequency import mean_log_freq, tokenize_words

PACKAGE_DIR = Path(__file__).resolve().parent
DATA_DIR = PACKAGE_DIR / "data"
DEFAULT_SOURCE = (
    PACKAGE_DIR.parent
    / "rewritefeature"
    / "Practice_Passages_by_Lexile_Level.md"
)
PASSAGES_CSV = DATA_DIR / "passages.csv"

FOOTER_RE = re.compile(r"Texas Middle School Fluency", re.I)
PAGE_MARK_RE = re.compile(r"^<!--\s*page\b", re.I)
ONLY_INT_RE = re.compile(r"^\d+$")
LEXILE_RE = re.compile(r"^Lexile:\s*(\d+)\s*$", re.I)
SOURCE_RE = re.compile(r"^Source:\s*", re.I)
TCLD_RE = re.compile(r"^TCLD Title:\s*", re.I)


def _is_noise_line(line: str) -> bool:
    # Running word counts, page markers, copyright footers, blank-ish lines.
    stripped = line.strip()
    if not stripped:
        return True
    if PAGE_MARK_RE.match(stripped):
        return True
    if FOOTER_RE.search(stripped):
        return True
    if ONLY_INT_RE.match(stripped):
        return True
    if stripped.startswith("_Source:"):
        return True
    if stripped.startswith("# "):
        return True
    return False


def extract_passages(source_path: Path) -> list[dict]:
    # Split the MD/PDF extract on Lexile labels; keep the body under each one.
    raw = source_path.read_text(encoding="utf-8")
    lines = raw.splitlines()
    passages: list[dict] = []
    i = 0
    while i < len(lines):
        match = LEXILE_RE.match(lines[i].strip())
        if not match:
            i += 1
            continue
        lexile = int(match.group(1))
        i += 1
        # Skip Source / leftover header lines before the real prose.
        while i < len(lines):
            stripped = lines[i].strip()
            if (
                SOURCE_RE.match(stripped)
                or TCLD_RE.match(stripped)
                or stripped in {"Original Work", "TAKS 2006", "TAAS 2001", "TAAS 2002"}
                or re.match(r"^(TAKS|TAAS|SDAA)\b", stripped)
                or _is_noise_line(lines[i])
            ):
                i += 1
                continue
            break
        body: list[str] = []
        while i < len(lines):
            stripped = lines[i].strip()
            # Next passage starts at its Lexile line (title may sit above it).
            if LEXILE_RE.match(stripped) or TCLD_RE.match(stripped):
                break
            # Short title line just above the next TCLD/Lexile — don't include it.
            if (
                stripped
                and _looks_like_title(stripped)
                and _next_passage_header_soon(lines, i)
            ):
                break
            if not _is_noise_line(lines[i]):
                body.append(stripped)
            i += 1
        text = " ".join(body)
        text = re.sub(r"\s+", " ", text).strip()
        if text:
            passages.append({"text": text, "lexile": lexile})
    return passages


def _looks_like_title(line: str) -> bool:
    # Titles are short and don't end like a finished sentence.
    if len(line) > 80:
        return False
    # Allow straight or curly closing quotes after punctuation.
    if re.search(r'[.!?]["”]?$', line):
        return False
    return True


def _next_passage_header_soon(lines: list[str], index: int, window: int = 4) -> bool:
    # True if TCLD Title / Lexile appears within the next few non-noise lines.
    seen = 0
    for j in range(index + 1, len(lines)):
        stripped = lines[j].strip()
        if _is_noise_line(lines[j]):
            continue
        if LEXILE_RE.match(stripped) or TCLD_RE.match(stripped):
            return True
        seen += 1
        if seen >= window:
            return False
    return False


def write_passages_csv(passages: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["text", "lexile"])
        writer.writeheader()
        for row in passages:
            writer.writerow(row)


def load_passages_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    return [{"text": row["text"], "lexile": int(row["lexile"])} for row in rows]


def features_for(text: str) -> tuple[float, float]:
    mean_lf = mean_log_freq(tokenize_words(text))
    mean_sl = mean_sentence_length(text)
    return mean_lf, mean_sl


def fit_lexile_model(passages: list[dict], seed: int = 0):
    # lexile = A + B * mean_log_freq + C * mean_sentence_length
    rows = []
    for item in passages:
        mean_lf, mean_sl = features_for(item["text"])
        rows.append((item["text"], item["lexile"], mean_lf, mean_sl))

    rng = random.Random(seed)
    order = list(range(len(rows)))
    rng.shuffle(order)
    split = max(1, int(0.8 * len(order)))
    train_idx, test_idx = order[:split], order[split:]
    if not test_idx:
        test_idx = train_idx[-1:]
        train_idx = train_idx[:-1]

    def matrix(indices):
        x = np.array([[1.0, rows[i][2], rows[i][3]] for i in indices], dtype=float)
        y = np.array([rows[i][1] for i in indices], dtype=float)
        return x, y

    x_train, y_train = matrix(train_idx)
    coeffs, _, _, _ = np.linalg.lstsq(x_train, y_train, rcond=None)
    a, b, c = (float(v) for v in coeffs)

    x_test, y_test = matrix(test_idx)
    pred = x_test @ np.array([a, b, c])
    abs_err = np.abs(pred - y_test)
    mae_lexile = float(np.mean(abs_err))
    mae_grade = float(
        np.mean([abs(lexile_to_grade(p) - lexile_to_grade(t)) for p, t in zip(pred, y_test)])
    )

    worst = sorted(
        (
            {
                "text": rows[i][0],
                "actual": rows[i][1],
                "predicted": float(pred[j]),
                "abs_err": float(abs_err[j]),
            }
            for j, i in enumerate(test_idx)
        ),
        key=lambda item: item["abs_err"],
        reverse=True,
    )[:10]

    return {
        "A": a,
        "B": b,
        "C": c,
        "n_train": len(train_idx),
        "n_test": len(test_idx),
        "mae_lexile": mae_lexile,
        "mae_grade": mae_grade,
        "worst": worst,
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Refit Lexile formula from labeled passages.")
    parser.add_argument(
        "source",
        nargs="?",
        default=str(DEFAULT_SOURCE),
        help="Markdown/text extract of Lexile-labeled practice passages",
    )
    parser.add_argument(
        "--csv",
        default=str(PASSAGES_CSV),
        help="Where to write/read passages.csv",
    )
    parser.add_argument(
        "--skip-extract",
        action="store_true",
        help="Reuse an existing passages.csv instead of re-extracting",
    )
    args = parser.parse_args(argv)

    csv_path = Path(args.csv)
    if not args.skip_extract:
        source = Path(args.source)
        if not source.exists():
            raise SystemExit(f"source not found: {source}")
        passages = extract_passages(source)
        if not passages:
            raise SystemExit(f"no passages extracted from {source}")
        write_passages_csv(passages, csv_path)
        print(f"Wrote {len(passages)} passages to {csv_path}")
        print("\n=== First 3 extracted passages (spot-check) ===\n")
        for i, row in enumerate(passages[:3], start=1):
            print(f"--- passage {i} | Lexile {row['lexile']} ---")
            print(row["text"])
            print()
    else:
        passages = load_passages_csv(csv_path)
        print(f"Loaded {len(passages)} passages from {csv_path}")

    result = fit_lexile_model(passages)
    print("=== Fit (80% train / 20% test, seed=0) ===")
    print(f"A (LEXILE_INTERCEPT)            = {result['A']:.6f}")
    print(f"B (LEXILE_COEF_WORD_FREQ)       = {result['B']:.6f}")
    print(f"C (LEXILE_COEF_SENTENCE_LENGTH) = {result['C']:.6f}")
    print(f"train n={result['n_train']}  test n={result['n_test']}")
    print(f"test MAE Lexile = {result['mae_lexile']:.1f}")
    print(f"test MAE grades = {result['mae_grade']:.3f}")
    print("\n=== 10 worst test passages ===")
    for item in result["worst"]:
        snippet = item["text"][:60].replace("\n", " ")
        print(
            f"  actual={item['actual']:.0f}  pred={item['predicted']:.1f}  "
            f"err={item['abs_err']:.1f}  {snippet!r}"
        )


if __name__ == "__main__":
    main()
