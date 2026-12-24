"""Turn data/corpus.csv into the folder + labels CSV that flow_baseline expects.

The corpus has no human grade-level labels. This script uses
Flesch-Kincaid-Grade-Level as a PROXY grade:
  - negative values are clamped up to 0 (K)
  - values above 12 are clamped down to 12 (so hard texts stay in the 9-12 band)

Every row is written as source "human" (all excerpts are human-written).

Usage (from the project root):
  python -m reading_level.scripts.corpus_to_baseline
  python -m reading_level.scripts.corpus_to_baseline --csv data/corpus.csv --out data/corpus_passages
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CSV = PROJECT_ROOT / "data" / "corpus.csv"
DEFAULT_OUT = PROJECT_ROOT / "data" / "corpus_passages"
DEFAULT_LABELS = PROJECT_ROOT / "data" / "corpus_labels.csv"


def proxy_grade(raw: str) -> float:
    """Flesch-Kincaid grade clamped to the K-12 range."""
    return round(min(12.0, max(0.0, float(raw))), 2)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build flow_baseline inputs from corpus.csv")
    parser.add_argument("--csv", default=str(DEFAULT_CSV))
    parser.add_argument("--out", default=str(DEFAULT_OUT))
    parser.add_argument("--labels", default=str(DEFAULT_LABELS))
    args = parser.parse_args()

    csv.field_size_limit(10**9)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    written = 0
    with open(args.csv, encoding="utf-8", newline="") as src, open(
        args.labels, "w", encoding="utf-8", newline=""
    ) as labels:
        writer = csv.writer(labels)
        writer.writerow(["filename", "grade", "source"])
        for row in csv.DictReader(src):
            excerpt = (row.get("Excerpt") or "").strip()
            if not excerpt:
                continue
            name = f"{row['ID']}.txt"
            (out_dir / name).write_text(excerpt + "\n", encoding="utf-8")
            writer.writerow([name, proxy_grade(row["Flesch-Kincaid-Grade-Level"]), "human"])
            written += 1

    print(f"Wrote {written} passages to {out_dir}")
    print(f"Wrote labels to {args.labels}")


if __name__ == "__main__":
    main()
