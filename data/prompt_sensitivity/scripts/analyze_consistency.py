"""Consistency analysis across the 3 prompt variants for each ambiguity judge.

Reads each metric's per-(claim, variant) CSV written by ``run_prompt_sensitivity.py``
and reports, per claim and per metric, how much the verdict moves when only the
judge instruction wording changes (model and all data inputs held fixed).

For binary/int metrics (phi_ti, phi_er, phi_ic, phi_tr, ambiguity_awareness_failure):
  - per claim: unanimous (bool), majority value, flips vs. variant 1 (baseline)
  - per metric: % claims unanimous across all 3 variants, mean pairwise agreement rate
    (raw, chance-uncorrected), and Fleiss' kappa across all 3 variants (chance-corrected;
    the primary reliability number -- see data/prompt_sensitivity/RESULTS.md)

For continuous metrics (phi_fa, geographic/temporal underspecification + D/M,
polysemy ratio):
  - per claim: mean, stdev, range across the 3 variants
  - per metric: mean stdev, mean range, Pearson correlation of each variant vs. variant 1,
    and ICC(2,1) across all 3 variants (two-way random, absolute agreement -- the primary
    reliability number, since Pearson ignores systematic level offsets between variants)

Output:
  data/prompt_sensitivity/<type>/<metric>_consistency.csv  (per-claim detail)
  data/prompt_sensitivity/summary.json                     (per-metric rollup)

Usage:
    python3 analyze_consistency.py
    python3 analyze_consistency.py --metric false_attribution
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

try:
    csv.field_size_limit(sys.maxsize)
except OverflowError:
    csv.field_size_limit(2**31 - 1)

_SCRIPTS_DIR = Path(__file__).resolve().parent
_PROMPT_SENSITIVITY_DIR = _SCRIPTS_DIR.parent

# metric_name -> (ambiguity_type, primary_field, kind)
#
# internal_contradiction is intentionally excluded: it moved off the
# multi-variant Fleiss'-kappa framework (single production prompt now,
# see metrics/reasoning_internal_contradiction.py) and is validated instead
# via a ground-truth-injected accuracy test -- see
# experiment_internal_contradiction_groundtruth*.py and RESULTS.md.
METRIC_SPECS: dict[str, tuple[str, str, str]] = {
    "false_attribution": ("grounding", "phi_fa", "continuous"),
    "instruction_ambiguity": ("grounding", "phi_ti", "binary"),
    "ambiguity_awareness_failure": ("reasoning", "ambiguity_awareness_failure", "binary"),
    "evidence_reasoning_failure": ("reasoning", "phi_er", "binary"),
    "temporal_reasoning_failure": ("reasoning", "phi_tr", "binary"),
    "lexical_polysemy": ("claim", "claim_level_score_approx", "continuous"),
    "geographic_underspecification": ("claim", "geographic_underspecification", "continuous"),
    "temporal_underspecification": ("claim", "temporal_underspecification", "continuous"),
}

def _n_variants(rows: list[dict[str, str]]) -> int:
    """Infer variant count from data (metrics were pruned to different counts
    per metric -- most kept 3, instruction_ambiguity kept 2)."""
    variants = {int(str(row.get("variant") or "0") or 0) for row in rows}
    variants.discard(0)
    return max(variants) if variants else 0


def _metric_csv_path(metric: str) -> Path:
    ambiguity_type, _, _ = METRIC_SPECS[metric]
    return _PROMPT_SENSITIVITY_DIR / ambiguity_type / f"{metric}.csv"


def _consistency_csv_path(metric: str) -> Path:
    ambiguity_type, _, _ = METRIC_SPECS[metric]
    return _PROMPT_SENSITIVITY_DIR / ambiguity_type / f"{metric}_consistency.csv"


def _load_rows(metric: str) -> list[dict[str, str]]:
    path = _metric_csv_path(metric)
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _to_float(value: str) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _pearson_corr(xs: list[float], ys: list[float]) -> float | None:
    if len(xs) < 2 or len(xs) != len(ys):
        return None
    mean_x, mean_y = statistics.mean(xs), statistics.mean(ys)
    num = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys))
    den_x = sum((x - mean_x) ** 2 for x in xs) ** 0.5
    den_y = sum((y - mean_y) ** 2 for y in ys) ** 0.5
    if den_x == 0.0 or den_y == 0.0:
        return None
    return num / (den_x * den_y)


def fleiss_kappa(rows: list[list[int]]) -> float | None:
    """Standard Fleiss (1971) kappa for binary (0/1) ratings.

    ``rows`` is one row per subject (claim), each a length-k list of 0/1
    ratings (one per rater/variant). All rows must have the same k.
    """
    if not rows:
        return None
    n = len(rows)
    k = len(rows[0])
    if k < 2:
        return None
    cats = (0, 1)
    n_ij = [[sum(1 for x in row if x == c) for c in cats] for row in rows]
    p_j = [sum(row[j] for row in n_ij) / (n * k) for j in range(len(cats))]
    p_i = [(sum(x * x for x in row) - k) / (k * (k - 1)) for row in n_ij]
    p_bar = sum(p_i) / n
    p_e = sum(p * p for p in p_j)
    if 1 - p_e == 0:
        return None
    return (p_bar - p_e) / (1 - p_e)


def icc_2_1(rows: list[list[float]]) -> float | None:
    """ICC(2,1): two-way random effects, absolute agreement, single rater
    (Shrout & Fleiss 1979). ``rows`` is one row per subject (claim), each a
    length-k list of continuous ratings (one per rater/variant).
    """
    if not rows:
        return None
    n = len(rows)
    k = len(rows[0])
    if n < 2 or k < 2:
        return None
    grand = sum(v for row in rows for v in row) / (n * k)
    row_means = [sum(row) / k for row in rows]
    col_means = [sum(rows[i][j] for i in range(n)) / n for j in range(k)]
    ssr = k * sum((rm - grand) ** 2 for rm in row_means)
    ssc = n * sum((cm - grand) ** 2 for cm in col_means)
    sst = sum((v - grand) ** 2 for row in rows for v in row)
    sse = sst - ssr - ssc
    df_r, df_c, df_e = n - 1, k - 1, (n - 1) * (k - 1)
    if df_e <= 0:
        return None
    msr = ssr / df_r
    msc = ssc / df_c
    mse = sse / df_e
    denom = msr + (k - 1) * mse + k * (msc - mse) / n
    if denom == 0:
        return None
    return (msr - mse) / denom


def analyze_binary_metric(metric: str, field: str, rows: list[dict[str, str]]) -> dict[str, Any]:
    n_variants = _n_variants(rows)
    by_claim: dict[str, dict[int, int]] = defaultdict(dict)
    claim_text: dict[str, str] = {}
    n_errors = 0

    for row in rows:
        claim_id = str(row.get("claim_id") or "")
        claim_text[claim_id] = str(row.get("claim") or "")
        variant = int(str(row.get("variant") or "0") or 0)
        raw_val = str(row.get(field) or "")
        if str(row.get("error") or "").strip() or raw_val in ("", "unknown"):
            n_errors += 1
            continue
        try:
            by_claim[claim_id][variant] = int(float(raw_val))
        except ValueError:
            n_errors += 1

    per_claim_rows: list[dict[str, Any]] = []
    unanimous_count = 0
    pair_agree: Counter[tuple[int, int]] = Counter()
    pair_total: Counter[tuple[int, int]] = Counter()
    complete_claims = 0

    for claim_id, values in by_claim.items():
        if len(values) != n_variants:
            continue
        complete_claims += 1
        vals = [values[v] for v in range(1, n_variants + 1)]
        unanimous = len(set(vals)) == 1
        if unanimous:
            unanimous_count += 1
        majority_val = Counter(vals).most_common(1)[0][0]
        flips_vs_v1 = sum(1 for v in vals[1:] if v != vals[0])

        for i in range(1, n_variants + 1):
            for j in range(i + 1, n_variants + 1):
                pair_total[(i, j)] += 1
                if values[i] == values[j]:
                    pair_agree[(i, j)] += 1

        per_claim_rows.append(
            {
                "claim_id": claim_id,
                "claim": claim_text.get(claim_id, ""),
                **{f"variant_{v}": values[v] for v in range(1, n_variants + 1)},
                "unanimous": unanimous,
                "majority_value": majority_val,
                "flips_vs_variant_1": flips_vs_v1,
            }
        )

    pairwise_rates = [
        pair_agree[k] / pair_total[k] for k in pair_total if pair_total[k] > 0
    ]
    kappa_rows = [
        [values[v] for v in range(1, n_variants + 1)]
        for values in by_claim.values()
        if len(values) == n_variants
    ]
    summary = {
        "metric": metric,
        "field": field,
        "kind": "binary",
        "n_claims_complete": complete_claims,
        "n_rows_with_errors": n_errors,
        "pct_unanimous": (unanimous_count / complete_claims) if complete_claims else None,
        "mean_pairwise_agreement": (sum(pairwise_rates) / len(pairwise_rates)) if pairwise_rates else None,
        "fleiss_kappa": fleiss_kappa(kappa_rows),
    }
    return {"per_claim_rows": per_claim_rows, "summary": summary}


def analyze_continuous_metric(metric: str, field: str, rows: list[dict[str, str]]) -> dict[str, Any]:
    n_variants = _n_variants(rows)
    by_claim: dict[str, dict[int, float]] = defaultdict(dict)
    claim_text: dict[str, str] = {}
    n_errors = 0

    for row in rows:
        claim_id = str(row.get("claim_id") or "")
        claim_text[claim_id] = str(row.get("claim") or "")
        variant = int(str(row.get("variant") or "0") or 0)
        raw_val = str(row.get(field) or "")
        if str(row.get("error") or "").strip() or raw_val in ("", "unknown"):
            n_errors += 1
            continue
        val = _to_float(raw_val)
        if val is None:
            n_errors += 1
            continue
        by_claim[claim_id][variant] = val

    per_claim_rows: list[dict[str, Any]] = []
    stdevs: list[float] = []
    ranges: list[float] = []
    variant_series: dict[int, list[float]] = defaultdict(list)
    complete_claims = 0

    for claim_id, values in by_claim.items():
        if len(values) != n_variants:
            continue
        complete_claims += 1
        vals = [values[v] for v in range(1, n_variants + 1)]
        stdev = statistics.pstdev(vals)
        rng = max(vals) - min(vals)
        stdevs.append(stdev)
        ranges.append(rng)
        for v in range(1, n_variants + 1):
            variant_series[v].append(values[v])

        per_claim_rows.append(
            {
                "claim_id": claim_id,
                "claim": claim_text.get(claim_id, ""),
                **{f"variant_{v}": values[v] for v in range(1, n_variants + 1)},
                "mean": statistics.mean(vals),
                "stdev": stdev,
                "range": rng,
            }
        )

    correlations = {}
    if complete_claims >= 2:
        for v in range(2, n_variants + 1):
            correlations[f"variant_1_vs_variant_{v}"] = _pearson_corr(variant_series[1], variant_series[v])

    icc_rows = [
        [values[v] for v in range(1, n_variants + 1)]
        for values in by_claim.values()
        if len(values) == n_variants
    ]
    summary = {
        "metric": metric,
        "field": field,
        "kind": "continuous",
        "n_claims_complete": complete_claims,
        "n_rows_with_errors": n_errors,
        "mean_stdev": (sum(stdevs) / len(stdevs)) if stdevs else None,
        "mean_range": (sum(ranges) / len(ranges)) if ranges else None,
        "correlations_vs_variant_1": correlations,
        "icc_2_1": icc_2_1(icc_rows),
    }
    return {"per_claim_rows": per_claim_rows, "summary": summary}


def write_consistency_csv(metric: str, per_claim_rows: list[dict[str, Any]]) -> None:
    if not per_claim_rows:
        return
    path = _consistency_csv_path(metric)
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(per_claim_rows[0].keys())
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(per_claim_rows)
    print(f"Wrote: {path.resolve()}", flush=True)


def analyze_metric(metric: str) -> dict[str, Any]:
    ambiguity_type, field, kind = METRIC_SPECS[metric]
    rows = _load_rows(metric)
    if not rows:
        print(f"[{metric}] no data found at {_metric_csv_path(metric)} — skipping", flush=True)
        return {"metric": metric, "type": ambiguity_type, "field": field, "kind": kind, "n_claims_complete": 0}

    if kind == "binary":
        result = analyze_binary_metric(metric, field, rows)
    else:
        result = analyze_continuous_metric(metric, field, rows)

    write_consistency_csv(metric, result["per_claim_rows"])
    summary = {"type": ambiguity_type, **result["summary"]}
    print(f"[{metric}] {json.dumps(summary, indent=None)}", flush=True)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze cross-variant consistency for the prompt-sensitivity sweep.")
    parser.add_argument(
        "--metric",
        action="append",
        choices=[*METRIC_SPECS.keys(), "all"],
        help="Metric(s) to analyze. Repeat for multiple, or pass 'all'. Default: all.",
    )
    args = parser.parse_args()

    metrics = args.metric or ["all"]
    selected = list(METRIC_SPECS.keys()) if "all" in metrics else list(dict.fromkeys(metrics))

    summary_by_metric = {m: analyze_metric(m) for m in selected}

    summary_path = _PROMPT_SENSITIVITY_DIR / "summary.json"
    summary_path.write_text(json.dumps(summary_by_metric, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote: {summary_path.resolve()}", flush=True)


if __name__ == "__main__":
    main()
