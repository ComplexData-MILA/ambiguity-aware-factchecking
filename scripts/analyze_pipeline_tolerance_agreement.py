#!/usr/bin/env python3
"""Tolerance-based agreement analysis for pipeline judge results.

This complements kappa on discrete levels by measuring score proximity:
two ratings agree under tolerance delta when |score_a - score_b| <= delta.
"""
from __future__ import annotations

import argparse
import json
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

TASKS = ["claim_ambiguity", "evidence_ambiguity", "grounding_ambiguity", "reasoning_ambiguity"]


def load_raw_rows(in_dir: Path) -> pd.DataFrame:
    merged_path = in_dir / "raw_judgments.jsonl"
    paths: list[Path]
    if merged_path.exists():
        paths = [merged_path]
    else:
        paths = sorted(in_dir.glob("raw_judgments__*.jsonl"))
    if not paths:
        raise SystemExit(f"No raw judgments found in {in_dir}")

    rows: list[dict] = []
    for p in paths:
        for line in p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rows.append(json.loads(line))
    if not rows:
        raise SystemExit(f"Raw judgment files are empty in {in_dir}")
    return pd.DataFrame(rows)


def pairwise_tolerance_table(raw: pd.DataFrame, deltas: list[float]) -> pd.DataFrame:
    out_rows: list[dict] = []
    clean = raw[raw["error"].isna()].copy()
    clean["ambiguity_score"] = pd.to_numeric(clean["ambiguity_score"], errors="coerce")
    clean = clean.dropna(subset=["ambiguity_score"])
    clean["rater"] = clean["judge"].astype(str) + "::" + clean["prompt_variant"].astype(str)

    for task in TASKS:
        sub = clean[clean["task"] == task]
        if sub.empty:
            continue
        pivot = sub.pivot_table(index="claim_id", columns="rater", values="ambiguity_score", aggfunc="first")
        raters = list(pivot.columns)
        for r1, r2 in combinations(raters, 2):
            pairs = pivot[[r1, r2]].dropna()
            if len(pairs) == 0:
                continue
            abs_diff = (pairs[r1] - pairs[r2]).abs()
            base = {
                "task": task,
                "rater_a": r1,
                "rater_b": r2,
                "n_common": len(pairs),
                "mean_abs_diff": float(abs_diff.mean()),
                "median_abs_diff": float(abs_diff.median()),
            }
            for d in deltas:
                base[f"agree_le_{d:.3f}"] = float((abs_diff <= d).mean())
            out_rows.append(base)
    return pd.DataFrame(out_rows)


def tolerant_pairwise_kappa(a: pd.Series, b: pd.Series, delta: float) -> tuple[float, float, float]:
    """Return (po, pe, kappa) under tolerance match |a-b|<=delta."""
    da = pd.to_numeric(a, errors="coerce").dropna()
    db = pd.to_numeric(b, errors="coerce").dropna()
    idx = da.index.intersection(db.index)
    if len(idx) == 0:
        return float("nan"), float("nan"), float("nan")
    xa = da.loc[idx]
    xb = db.loc[idx]
    po = float((xa.sub(xb).abs() <= delta).mean())

    pa = xa.value_counts(normalize=True)
    pb = xb.value_counts(normalize=True)
    pe = 0.0
    for va, pva in pa.items():
        for vb, pvb in pb.items():
            if abs(float(va) - float(vb)) <= delta:
                pe += float(pva) * float(pvb)
    if pe >= 1.0:
        kappa = 1.0
    else:
        kappa = (po - pe) / (1 - pe)
    return po, pe, float(kappa)


def tolerant_multirater_kappa(pivot: pd.DataFrame, delta: float) -> tuple[float, float, float]:
    """Generalized multi-rater kappa under tolerance match |a-b|<=delta."""
    complete = pivot.dropna()
    if complete.empty:
        return float("nan"), float("nan"), float("nan")
    vals = complete.to_numpy(dtype=float)
    n_items, n_raters = vals.shape
    if n_raters < 2:
        return float("nan"), float("nan"), float("nan")

    pair_denom = n_raters * (n_raters - 1) / 2.0
    pi_values = []
    for i in range(n_items):
        row = vals[i]
        agree_pairs = 0
        for a in range(n_raters):
            for b in range(a + 1, n_raters):
                if abs(float(row[a]) - float(row[b])) <= delta:
                    agree_pairs += 1
        pi_values.append(agree_pairs / pair_denom)
    p_bar = float(np.mean(pi_values))

    flat = pd.Series(vals.ravel())
    p = flat.value_counts(normalize=True)
    p_e = 0.0
    for va, pva in p.items():
        for vb, pvb in p.items():
            if abs(float(va) - float(vb)) <= delta:
                p_e += float(pva) * float(pvb)
    if p_e >= 1.0:
        kappa = 1.0
    else:
        kappa = (p_bar - p_e) / (1 - p_e)
    return p_bar, float(p_e), float(kappa)


def tolerance_kappa_by_task(raw: pd.DataFrame, deltas: list[float]) -> pd.DataFrame:
    rows: list[dict] = []
    clean = raw[raw["error"].isna()].copy()
    clean["ambiguity_score"] = pd.to_numeric(clean["ambiguity_score"], errors="coerce")
    clean = clean.dropna(subset=["ambiguity_score"])
    clean["rater"] = clean["judge"].astype(str) + "::" + clean["prompt_variant"].astype(str)

    for task in TASKS:
        sub = clean[clean["task"] == task]
        if sub.empty:
            continue
        pivot = sub.pivot_table(index="claim_id", columns="rater", values="ambiguity_score", aggfunc="first")
        raters = list(pivot.columns)
        for delta in deltas:
            pair_po: list[float] = []
            pair_pe: list[float] = []
            pair_k: list[float] = []
            pair_n: list[int] = []
            for r1, r2 in combinations(raters, 2):
                overlap = pivot[[r1, r2]].dropna()
                if overlap.empty:
                    continue
                po, pe, kappa = tolerant_pairwise_kappa(overlap[r1], overlap[r2], delta)
                pair_po.append(po)
                pair_pe.append(pe)
                pair_k.append(kappa)
                pair_n.append(len(overlap))

            p_bar, p_e, multi_k = tolerant_multirater_kappa(pivot, delta)
            rows.append({
                "task": task,
                "delta": float(delta),
                "n_raters": len(raters),
                "n_pairs": len(pair_k),
                "n_complete_items": int(len(pivot.dropna())),
                "mean_pairwise_observed_agreement": float(np.mean(pair_po)) if pair_po else float("nan"),
                "mean_pairwise_expected_agreement": float(np.mean(pair_pe)) if pair_pe else float("nan"),
                "mean_pairwise_tolerant_kappa": float(np.mean(pair_k)) if pair_k else float("nan"),
                "mean_pairwise_overlap_n": float(np.mean(pair_n)) if pair_n else float("nan"),
                "multirater_observed_agreement": p_bar,
                "multirater_expected_agreement": p_e,
                "multirater_tolerant_kappa": multi_k,
            })
    return pd.DataFrame(rows)


def summarize_tolerance(pairwise: pd.DataFrame, deltas: list[float]) -> pd.DataFrame:
    rows: list[dict] = []
    for task in sorted(pairwise["task"].unique()):
        sub = pairwise[pairwise["task"] == task]
        if sub.empty:
            continue
        row: dict[str, float | str] = {
            "task": task,
            "n_pairs": int(len(sub)),
            "mean_abs_diff": float(sub["mean_abs_diff"].mean()),
            "median_abs_diff": float(sub["median_abs_diff"].median()),
        }
        for d in deltas:
            col = f"agree_le_{d:.3f}"
            row[col] = float(sub[col].mean())
        rows.append(row)
    return pd.DataFrame(rows)


def df_to_md(df: pd.DataFrame, digits: int = 3) -> str:
    def cell(v):
        if isinstance(v, float):
            if np.isnan(v):
                return "n/a"
            return f"{v:.{digits}f}"
        if isinstance(v, (int, np.integer)):
            return str(int(v))
        return str(v)

    cols = list(df.columns)
    header = "| " + " | ".join(cols) + " |"
    sep = "| " + " | ".join("---" for _ in cols) + " |"
    rows = ["| " + " | ".join(cell(v) for v in row) + " |" for row in df.itertuples(index=False, name=None)]
    return "\n".join([header, sep] + rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--in-dir", required=True, help="Directory containing raw_judgments.jsonl or raw_judgments__*.jsonl")
    parser.add_argument("--out-dir", required=True, help="Output directory for tolerance analysis")
    parser.add_argument(
        "--deltas",
        nargs="+",
        type=float,
        default=[0.05, 0.10],
        help="Tolerance thresholds in score space (default: 0.05 0.10)",
    )
    args = parser.parse_args()

    in_dir = Path(args.in_dir)
    out_dir = Path(args.out_dir)
    deltas = sorted({float(x) for x in args.deltas if float(x) >= 0.0})
    if not deltas:
        raise SystemExit("No valid deltas provided")

    raw = load_raw_rows(in_dir)
    pairwise = pairwise_tolerance_table(raw, deltas)
    if pairwise.empty:
        raise SystemExit("No pairwise overlap found to compute tolerance agreement")
    summary = summarize_tolerance(pairwise, deltas)
    kappa_summary = tolerance_kappa_by_task(raw, deltas)

    out_dir.mkdir(parents=True, exist_ok=True)
    pairwise.to_csv(out_dir / "tolerance_pairwise_by_task.csv", index=False)
    summary.to_csv(out_dir / "tolerance_summary_by_task.csv", index=False)
    kappa_summary.to_csv(out_dir / "tolerance_kappa_by_task.csv", index=False)

    lines = ["# Tolerance-based agreement summary", ""]
    lines.append(f"Input dir: `{in_dir}`")
    lines.append(f"Deltas: {', '.join(f'{d:.3f}' for d in deltas)}")
    lines.append("")
    lines.append("## By task (averaged across rater pairs)")
    lines.append("")
    lines.append(df_to_md(summary))
    lines.append("")
    if not kappa_summary.empty:
        lines.append("## Kappa-style metrics under tolerance")
        lines.append("")
        lines.append(df_to_md(kappa_summary))
        lines.append("")
    (out_dir / "tolerance_summary_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote tolerance analysis to {out_dir}")


if __name__ == "__main__":
    main()
