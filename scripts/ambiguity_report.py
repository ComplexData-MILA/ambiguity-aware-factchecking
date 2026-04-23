#!/usr/bin/env python3
"""Summarise claim ambiguity CSV into a Markdown report.

Reads scores produced by ``claim_ambiguity.py`` (polysemy, vagueness,
temporal_underspecification, geo_underspecification) and writes:
- overall mean ambiguity (composite % and per-dimension means)
- the same broken down by ``veracity``
- which dimension is most problematic (by mean score and by per-claim max).
"""

from __future__ import annotations

import argparse
import csv
import statistics
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[1]

METRIC_KEYS = (
    "polysemy",
    "vagueness",
    "temporal_underspecification",
    "geo_underspecification",
)
METRIC_LABELS = {
    "polysemy": "Polysemy (lexical)",
    "vagueness": "Vagueness",
    "temporal_underspecification": "Temporal underspecification",
    "geo_underspecification": "Geographic underspecification",
}


def _parse_float(x: str | None) -> float | None:
    if x is None or str(x).strip() == "":
        return None
    try:
        return float(x)
    except ValueError:
        return None


def load_rows(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        rows: list[dict[str, Any]] = []
        for raw in reader:
            parsed: dict[str, Any] = dict(raw)
            for k in METRIC_KEYS:
                parsed[k] = _parse_float(raw.get(k))
            parsed["_veracity"] = (raw.get("veracity") or "").strip() or "(empty)"
            rows.append(parsed)
    return rows


def row_composite(row: dict[str, Any]) -> float | None:
    vals = [row[k] for k in METRIC_KEYS]
    if any(v is None for v in vals):
        return None
    return sum(vals) / len(vals)  # type: ignore[arg-type]


def mean_safe(xs: list[float]) -> float:
    return float(sum(xs) / len(xs)) if xs else 0.0


def dominant_metric_shares(rows: list[dict[str, Any]]) -> dict[str, float]:
    """When a claim's max score is tied, split credit equally among tied metrics."""

    counts: dict[str, float] = {k: 0.0 for k in METRIC_KEYS}
    for row in rows:
        vals = {k: row.get(k) for k in METRIC_KEYS}
        if any(v is None for v in vals.values()):
            continue
        vlist = [float(vals[k]) for k in METRIC_KEYS]  # type: ignore[arg-type]
        m = max(vlist)
        winners = [k for k in METRIC_KEYS if abs(float(vals[k]) - m) < 1e-12]
        share = 1.0 / len(winners)
        for w in winners:
            counts[w] += share
    return counts


def build_report_md(*, source_csv: Path, rows: list[dict[str, Any]]) -> str:
    n = len(rows)
    valid_composite = [c for r in rows if (c := row_composite(r)) is not None]

    lines: list[str] = []
    lines.append("# Ambiguity summary report")
    lines.append("")
    lines.append(f"- **Source:** `{source_csv.as_posix()}`")
    lines.append(f"- **Generated (UTC):** {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append(f"- **Rows:** {n}")
    lines.append("")

    # Per-metric means (all claims with valid floats)
    metric_means: dict[str, float] = {}
    for k in METRIC_KEYS:
        xs = [float(r[k]) for r in rows if r.get(k) is not None]
        metric_means[k] = mean_safe(xs)

    composite_pct = mean_safe(valid_composite) * 100.0 if valid_composite else 0.0

    lines.append("## Overall ambiguity")
    lines.append("")
    lines.append(
        "**Composite score** is the mean of the four metrics (each on \\[0,1\\]); "
        "**composite %** is that mean × 100 (so 100% would mean every metric at 1.0 on average)."
    )
    lines.append("")
    lines.append(f"- **Composite ambiguity:** **{composite_pct:.2f}%** (mean of polysemy, vagueness, temporal, geo)")
    lines.append("")
    lines.append("| Dimension | Mean (0–1) |")
    lines.append("|-----------|------------|")
    for k in METRIC_KEYS:
        lines.append(f"| {METRIC_LABELS[k]} | {metric_means[k]:.4f} |")
    lines.append("")

    ranked = sorted(METRIC_KEYS, key=lambda k: metric_means[k], reverse=True)
    lines.append("### Most problematic dimension (by mean score)")
    lines.append("")
    for i, k in enumerate(ranked, start=1):
        lines.append(f"{i}. **{METRIC_LABELS[k]}** — mean {metric_means[k]:.4f}")
    lines.append("")

    shares = dominant_metric_shares(rows)
    total_share = sum(shares.values())
    lines.append("### How often each dimension is highest on a claim")
    lines.append("")
    lines.append(
        "For each claim, the metric with the largest value wins; ties split credit equally "
        "(so tied metrics each get 0.5 when two tie, etc.). "
        f"Credits sum to **{total_share:.0f}** (= number of claims with valid scores)."
    )
    lines.append("")
    lines.append("| Dimension | Win credits | % of claims |")
    lines.append("|-------------|-------------|-------------|")
    for k in sorted(METRIC_KEYS, key=lambda x: shares[x], reverse=True):
        pct = 100.0 * shares[k] / total_share if total_share else 0.0
        lines.append(f"| {METRIC_LABELS[k]} | {shares[k]:.2f} | {pct:.1f}% |")
    lines.append("")

    # By veracity
    by_ver: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_ver[r["_veracity"]].append(r)

    lines.append("## By veracity label")
    lines.append("")
    lines.append("| Veracity | Count | Composite % | Mean polysemy | Mean vagueness | Mean temporal | Mean geo |")
    lines.append("|----------|-------|---------------|---------------|----------------|---------------|----------|")

    for label in sorted(by_ver.keys(), key=lambda x: (x == "(empty)", x.lower())):
        group = by_ver[label]
        comp = [c for r in group if (c := row_composite(r)) is not None]
        comp_pct = mean_safe(comp) * 100.0 if comp else 0.0
        mp = mean_safe([float(r["polysemy"]) for r in group if r.get("polysemy") is not None])
        mv = mean_safe([float(r["vagueness"]) for r in group if r.get("vagueness") is not None])
        mt = mean_safe([float(r["temporal_underspecification"]) for r in group if r.get("temporal_underspecification") is not None])
        mg = mean_safe([float(r["geo_underspecification"]) for r in group if r.get("geo_underspecification") is not None])
        lines.append(
            f"| `{label}` | {len(group)} | {comp_pct:.2f} | {mp:.4f} | {mv:.4f} | {mt:.4f} | {mg:.4f} |"
        )
    lines.append("")

    # Per-veracity winner by mean
    lines.append("### Strongest dimension per veracity (by mean)")
    lines.append("")
    for label in sorted(by_ver.keys(), key=lambda x: (x == "(empty)", x.lower())):
        group = by_ver[label]
        local_means = {k: mean_safe([float(r[k]) for r in group if r.get(k) is not None]) for k in METRIC_KEYS}
        best = max(METRIC_KEYS, key=lambda k: local_means[k])
        lines.append(
            f"- **`{label}`** ({len(group)} claims): highest mean is **{METRIC_LABELS[best]}** "
            f"({local_means[best]:.4f})."
        )
    lines.append("")

    if n >= 2 and all(r.get("polysemy") is not None for r in rows):
        try:
            poly_vals = [float(r["polysemy"]) for r in rows]
            lines.append("## Optional: dispersion")
            lines.append("")
            lines.append(f"- Polysemy score stdev (all rows): **{statistics.stdev(poly_vals):.4f}**")
            lines.append("")
        except statistics.StatisticsError:
            pass

    return "\n".join(lines) + "\n"


def main() -> None:
    default_csv = _REPO_ROOT.joinpath("data", "fever_claims_slice_300_claim_ambiguity.csv")
    default_md = _REPO_ROOT.joinpath("data", "fever_claims_slice_300_ambiguity_report.md")

    parser = argparse.ArgumentParser(description="Build Markdown ambiguity report from claim_ambiguity CSV.")
    parser.add_argument(
        "--input",
        type=Path,
        default=default_csv,
        help="CSV from claim_ambiguity.py (default: data/fever_claims_slice_300_claim_ambiguity.csv).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=default_md,
        help="Output Markdown path.",
    )
    args = parser.parse_args()

    inp = args.input if args.input.is_absolute() else _REPO_ROOT.joinpath(args.input)
    out = args.output if args.output.is_absolute() else _REPO_ROOT.joinpath(args.output)

    if not inp.exists():
        raise SystemExit(f"Input not found: {inp}")

    rows = load_rows(inp)
    if not rows:
        raise SystemExit(f"No data rows in {inp}")

    md = build_report_md(source_csv=inp.resolve(), rows=rows)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(md, encoding="utf-8")
    print(f"Wrote report: {out.resolve()}")


if __name__ == "__main__":
    main()
