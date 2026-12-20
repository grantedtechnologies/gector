"""Measure flow metrics across a folder of passages to tune flow.py thresholds.

Usage:
  python -m reading_level.flow_baseline path/to/passages_dir path/to/labels.csv
  python -m reading_level.flow_baseline path/to/passages_dir path/to/labels.csv -o flow_baseline.txt

Expected CSV columns:
  filename,grade,source
  story1.txt,4,human
  story2.txt,6,ai
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
from pathlib import Path

from .flow import flow_metrics

# Grade bands we group passages into.
GRADE_BANDS = (
    ("K-2", 0.0, 2.5),
    ("3-5", 2.5, 5.5),
    ("6-8", 5.5, 8.5),
    ("9-12", 8.5, 13.0),
)

# Order of metrics in the report tables.
METRIC_NAMES = (
    "mean_length",
    "std_length",
    "length_variety",
    "short_share",
    "opener_share",
    "opener_run",
    "connective_rate",
    "and_starts",
)

# Metrics that have floor (10th percentile) or ceiling (90th percentile) suggestions.
FLOOR_METRICS = ("length_variety", "connective_rate")
CEILING_METRICS = ("short_share", "opener_share", "opener_run")


def parse_grade(raw: str) -> float | None:
    """Turn a grade string like 'K', '3', or '10' into a float (K -> 0.0)."""
    text = (raw or "").strip().lower()
    if not text:
        return None
    if text in ("k", "kg", "kindergarten"):
        return 0.0
    try:
        return float(text)
    except ValueError:
        return None


def grade_to_band(grade: float) -> str | None:
    """Map a numeric grade to K-2, 3-5, 6-8, or 9-12."""
    for label, low, high in GRADE_BANDS:
        if low <= grade < high:
            return label
    return None


def percentile(values: list[float], p: float) -> float:
    """Linear-interpolated percentile (p in 0..100), same as numpy's default."""
    ordered = sorted(values)
    n = len(ordered)
    if n == 0:
        return 0.0
    if n == 1:
        return float(ordered[0])
    pos = (p / 100.0) * (n - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    frac = pos - lo
    return ordered[lo] + frac * (ordered[hi] - ordered[lo])


def load_rows(passages_dir: Path, csv_path: Path) -> tuple[list[dict], list[str]]:
    """Read the CSV, load each .txt passage, and compute its flow_metrics."""
    rows = []
    skipped = []

    with csv_path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for i, raw in enumerate(reader, start=2):
            # Case-insensitive column lookup.
            row = {k.strip().lower(): (v or "").strip() for k, v in raw.items() if k}
            filename = row.get("filename") or row.get("file") or ""
            grade = parse_grade(row.get("grade", ""))
            source = (row.get("source") or "human").lower()

            if not filename:
                skipped.append(f"row {i}: missing filename")
                continue
            if grade is None:
                skipped.append(f"row {i} ({filename}): invalid grade {row.get('grade')!r}")
                continue
            band = grade_to_band(grade)
            if band is None:
                skipped.append(f"row {i} ({filename}): grade {grade:g} outside K-12")
                continue

            # Find the .txt file inside passages_dir.
            file_path = passages_dir / filename
            if not file_path.is_file() and not filename.endswith(".txt"):
                file_path = passages_dir / f"{filename}.txt"
            if not file_path.is_file():
                skipped.append(f"row {i} ({filename}): file not found")
                continue

            text = file_path.read_text(encoding="utf-8").strip()
            if not text:
                skipped.append(f"row {i} ({filename}): empty file")
                continue

            rows.append(
                {
                    "filename": filename,
                    "grade": grade,
                    "band": band,
                    "source": source,
                    "metrics": flow_metrics(text),
                }
            )

    return rows, skipped


def format_group_table(title: str, group: list[dict]) -> list[str]:
    """Build a 10th / 50th / 90th percentile table for one group of passages."""
    lines = [
        f"{title} (n={len(group)})",
        "-" * (len(title) + len(f" (n={len(group)})")),
    ]
    if not group:
        lines.append("  (no passages)")
        lines.append("")
        return lines

    lines.append(f"{'metric':<18}{'p10':>10}{'p50':>10}{'p90':>10}")
    for name in METRIC_NAMES:
        vals = [item["metrics"][name] for item in group]
        p10 = percentile(vals, 10)
        p50 = percentile(vals, 50)
        p90 = percentile(vals, 90)
        lines.append(f"{name:<18}{p10:>10.3f}{p50:>10.3f}{p90:>10.3f}")
    lines.append("")
    return lines


def build_report(rows: list[dict], skipped: list[str]) -> str:
    """Format the full flow_baseline.txt report."""
    lines = [
        "FLOW BASELINE REPORT",
        "====================",
        "",
        f"Total passages scored: {len(rows)}",
        f"Rows skipped:          {len(skipped)}",
        "",
    ]

    # Group by source (human, ai, or any other source present in the CSV).
    sources = sorted({r["source"] for r in rows})
    for source in sources:
        source_rows = [r for r in rows if r["source"] == source]
        lines.extend(format_group_table(f"SOURCE: {source.upper()} (all grades)", source_rows))
        for band_label, _, _ in GRADE_BANDS:
            band_rows = [r for r in source_rows if r["band"] == band_label]
            if band_rows:
                lines.extend(
                    format_group_table(f"  {source.upper()} | {band_label}", band_rows)
                )

    # Suggested thresholds from HUMAN passages only (review before editing flow.py).
    human_rows = [r for r in rows if r["source"] == "human"]
    lines.append("SUGGESTED THRESHOLDS (HUMAN ONLY)")
    lines.append("=================================")
    if not human_rows:
        lines.append("  (no human rows found)")
    else:
        lines.append(f"Based on {len(human_rows)} human passage(s). Review before changing flow.py.")
        lines.append("")
        lines.append("Floors (10th percentile of human passages):")
        for name in FLOOR_METRICS:
            vals = [r["metrics"][name] for r in human_rows]
            lines.append(f"  {name:<18} >= {percentile(vals, 10):.3f}")
        lines.append("")
        lines.append("Ceilings (90th percentile of human passages):")
        for name in CEILING_METRICS:
            vals = [r["metrics"][name] for r in human_rows]
            lines.append(f"  {name:<18} <= {percentile(vals, 90):.3f}")
    lines.append("")

    if skipped:
        lines.append("SKIPPED ROWS")
        lines.append("------------")
        for note in skipped:
            lines.append(f"  - {note}")
        lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Compute flow_metrics percentiles by source and grade band."
    )
    parser.add_argument("passages_dir", help="Folder containing .txt passage files")
    parser.add_argument(
        "labels_csv",
        help="CSV mapping filename -> grade and source (human or ai)",
    )
    parser.add_argument(
        "-o",
        "--output",
        default="flow_baseline.txt",
        help="Output report path (default: flow_baseline.txt)",
    )
    args = parser.parse_args(argv)

    passages_dir = Path(args.passages_dir)
    csv_path = Path(args.labels_csv)
    if not passages_dir.is_dir():
        print(f"Folder not found: {passages_dir}", file=sys.stderr)
        return 1
    if not csv_path.is_file():
        print(f"CSV not found: {csv_path}", file=sys.stderr)
        return 1

    rows, skipped = load_rows(passages_dir, csv_path)
    report = build_report(rows, skipped)

    out_path = Path(args.output)
    out_path.write_text(report, encoding="utf-8")
    print(f"Wrote {out_path}")

    # Also print the suggested thresholds section to the terminal.
    marker = "SUGGESTED THRESHOLDS (HUMAN ONLY)"
    idx = report.find(marker)
    if idx != -1:
        print()
        print(report[idx:].rstrip())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
