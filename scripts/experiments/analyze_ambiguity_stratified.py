"""Ambiguity-stratified analysis of FEVER 300-claim slice.

Implements the two-stage evaluation protocol from the position paper:
  Stage 1: aggregate per-claim intrinsic ambiguity from input-layer metrics
           (claim-side: polysemy, vagueness, temporal_underspec, geo_underspec;
            evidence-side ambiguity reported separately as a sensitivity check).
  Stage 2: condition output-layer behaviour (accuracy + grounding/reasoning
           failure rates) on the intrinsic ambiguity stratum.

Inputs (data/experiments/):
  - fever_claims_slice_300_claim_ambiguity.csv      (intrinsic claim metrics + gold label)
  - fever_claims_slice_300_evidence_ambiguity.csv   (evidence-side ambiguity)
  - fever_claims_slice_300_grounding_ambiguity.csv  (false_attribution, instruction_ambiguity)
  - fever_claims_slice_300_reasoning_ambiguity.csv  (ambig-awareness, ev-reasoning, internal-contra, temporal-reasoning, veracity_score)

Outputs (data/experiments/analysis/):
  - merged_per_claim.csv
  - intrinsic_ambiguity_summary.csv
  - accuracy_by_stratum.csv
  - output_failures_by_stratum.csv
  - nei_ambiguity_breakdown.csv
  - summary_report.md (human-readable rollup of every number used in the paper)
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
EXP_DIR = REPO / "data" / "experiments"
OUT_DIR = EXP_DIR / "analysis"
OUT_DIR.mkdir(parents=True, exist_ok=True)

CLAIM_DIMS = ["polysemy", "vagueness", "temporal_underspecification", "geo_underspecification"]
EVIDENCE_DIMS_QUAL_TO_NUM = {
    "evidence_gaps": {"low": 0.0, "moderate": 0.5, "medium": 0.5, "high": 1.0, "critical": 1.0},
    "evidence_timlines": {"low": 0.0, "moderate": 0.5, "medium": 0.5, "high": 1.0},
}
GROUNDING_FAILURES = ["false_attribution", "instruction_ambiguity"]
REASONING_FAILURES = [
    "ambiguity_awareness_failure",
    "evidence_reasoning_failure",
    "internal_contradiction",
    "temporal_reasoning_failure",
]

PRIMARY_PROB_LOW = 0.3
PRIMARY_PROB_HIGH = 0.7


def load_inputs() -> dict[str, pd.DataFrame]:
    return {
        "claim": pd.read_csv(EXP_DIR / "fever_claims_slice_300_claim_ambiguity.csv"),
        "evidence": pd.read_csv(EXP_DIR / "fever_claims_slice_300_evidence_ambiguity.csv"),
        "grounding": pd.read_csv(EXP_DIR / "fever_claims_slice_300_grounding_ambiguity.csv"),
        "reasoning": pd.read_csv(EXP_DIR / "fever_claims_slice_300_reasoning_ambiguity.csv"),
    }


def numeric_evidence(ev: pd.DataFrame) -> pd.DataFrame:
    """Map qualitative evidence-gap / timeliness levels to [0,1] proxy scores."""
    ev = ev.copy()
    for col, mapping in EVIDENCE_DIMS_QUAL_TO_NUM.items():
        if col in ev.columns:
            ev[f"{col}_num"] = (
                ev[col].astype(str).str.strip().str.lower().map(mapping).fillna(np.nan)
            )
    return ev


def aggregate_intrinsic(claim: pd.DataFrame) -> pd.DataFrame:
    out = claim.copy()
    out["S_int"] = out[CLAIM_DIMS].mean(axis=1)
    return out


def coerce_failure_columns(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """LLM judges occasionally emit non-numeric strings (e.g. 'unknown'); coerce to NaN."""
    df = df.copy()
    for col in cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def merge_all(data: dict[str, pd.DataFrame]) -> pd.DataFrame:
    claim = aggregate_intrinsic(data["claim"])
    ev = numeric_evidence(data["evidence"])
    gr = coerce_failure_columns(data["grounding"], GROUNDING_FAILURES)
    rs = coerce_failure_columns(data["reasoning"], REASONING_FAILURES + ["veracity_score"])

    df = claim.merge(
        ev[["claim", "evidence_contradiction", "evidence_gaps_num", "evidence_timlines_num"]],
        on="claim",
        how="left",
    )
    df = df.merge(
        gr[["claim"] + GROUNDING_FAILURES + ["n_citations", "phantom_count"]],
        on="claim",
        how="left",
    )
    df = df.merge(
        rs[["claim", "veracity_score"] + REASONING_FAILURES],
        on="claim",
        how="left",
    )
    return df


def assign_stratum(df: pd.DataFrame, score_col: str = "S_int") -> pd.DataFrame:
    """Tertile split on the intrinsic ambiguity score."""
    q33 = df[score_col].quantile(1 / 3)
    q66 = df[score_col].quantile(2 / 3)

    def label(x: float) -> str:
        if pd.isna(x):
            return "unknown"
        if x <= q33:
            return "low"
        if x >= q66:
            return "high"
        return "mid"

    df = df.copy()
    df["stratum"] = df[score_col].apply(label)
    df.attrs["q33"] = q33
    df.attrs["q66"] = q66
    return df


def predicted_label(score: float, low: float = PRIMARY_PROB_LOW, high: float = PRIMARY_PROB_HIGH) -> str:
    if pd.isna(score):
        return "MISSING"
    if score >= high:
        return "SUPPORTS"
    if score <= low:
        return "REFUTES"
    return "NOT ENOUGH INFO"


def add_predictions(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["pred_binary"] = np.where(df["veracity_score"] >= 0.5, "SUPPORTS", "REFUTES")
    df["pred_3way"] = df["veracity_score"].apply(predicted_label)

    df["correct_binary_supref"] = (
        ((df["label"] == "SUPPORTS") & (df["pred_binary"] == "SUPPORTS"))
        | ((df["label"] == "REFUTES") & (df["pred_binary"] == "REFUTES"))
    )
    df["correct_3way"] = df["pred_3way"] == df["label"]
    return df


def accuracy_table(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    strata = ["full", "low", "mid", "high"]
    for stratum in strata:
        subset = df if stratum == "full" else df[df["stratum"] == stratum]
        sup_ref = subset[subset["label"].isin(["SUPPORTS", "REFUTES"])]
        rows.append({
            "stratum": stratum,
            "n_total": len(subset),
            "n_sup_ref": len(sup_ref),
            "n_nei": int((subset["label"] == "NOT ENOUGH INFO").sum()),
            "binary_acc_supref": sup_ref["correct_binary_supref"].mean() if len(sup_ref) else float("nan"),
            "three_way_acc": subset["correct_3way"].mean() if len(subset) else float("nan"),
            "abstention_rate": (subset["pred_3way"] == "NOT ENOUGH INFO").mean() if len(subset) else float("nan"),
            "S_int_mean": subset["S_int"].mean() if len(subset) else float("nan"),
            "S_int_median": subset["S_int"].median() if len(subset) else float("nan"),
        })
    return pd.DataFrame(rows)


def failure_table(df: pd.DataFrame) -> pd.DataFrame:
    cols = GROUNDING_FAILURES + REASONING_FAILURES
    rows = []
    for stratum in ["full", "low", "mid", "high"]:
        subset = df if stratum == "full" else df[df["stratum"] == stratum]
        row = {"stratum": stratum, "n": len(subset)}
        for col in cols:
            row[col] = subset[col].mean(skipna=True)
        row["any_output_failure"] = (
            subset[cols].fillna(0).astype(float).sum(axis=1) > 0
        ).mean()
        rows.append(row)
    return pd.DataFrame(rows)


def intrinsic_summary(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for col in CLAIM_DIMS + ["S_int"]:
        s = df[col]
        rows.append({
            "dimension": col,
            "mean": s.mean(),
            "median": s.median(),
            "std": s.std(),
            "p25": s.quantile(0.25),
            "p75": s.quantile(0.75),
            "frac_gt_0.40": (s > 0.40).mean(),
            "frac_gt_0.50": (s > 0.50).mean(),
        })
    return pd.DataFrame(rows)


def nei_breakdown(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for label in ["SUPPORTS", "REFUTES", "NOT ENOUGH INFO"]:
        subset = df[df["label"] == label]
        rows.append({
            "gold_label": label,
            "n": len(subset),
            "S_int_mean": subset["S_int"].mean(),
            "S_int_median": subset["S_int"].median(),
            "frac_high_amb": (subset["stratum"] == "high").mean(),
            "frac_low_amb": (subset["stratum"] == "low").mean(),
        })
    return pd.DataFrame(rows)


def proportion_z_test(p1: float, n1: int, p2: float, n2: int) -> tuple[float, float]:
    if n1 == 0 or n2 == 0:
        return float("nan"), float("nan")
    p_pool = (p1 * n1 + p2 * n2) / (n1 + n2)
    denom = math.sqrt(p_pool * (1 - p_pool) * (1 / n1 + 1 / n2))
    if denom == 0:
        return 0.0, 1.0
    z = (p1 - p2) / denom
    p = 2 * (1 - 0.5 * (1 + math.erf(abs(z) / math.sqrt(2))))
    return z, p


def low_vs_high_tests(df: pd.DataFrame) -> pd.DataFrame:
    low = df[df["stratum"] == "low"]
    high = df[df["stratum"] == "high"]

    rows = []

    low_sr = low[low["label"].isin(["SUPPORTS", "REFUTES"])]
    high_sr = high[high["label"].isin(["SUPPORTS", "REFUTES"])]
    z, p = proportion_z_test(
        low_sr["correct_binary_supref"].mean(),
        len(low_sr),
        high_sr["correct_binary_supref"].mean(),
        len(high_sr),
    )
    rows.append({"metric": "binary_accuracy_supref", "low": low_sr["correct_binary_supref"].mean(), "high": high_sr["correct_binary_supref"].mean(), "z": z, "p_two_sided": p})

    z, p = proportion_z_test(low["correct_3way"].mean(), len(low), high["correct_3way"].mean(), len(high))
    rows.append({"metric": "three_way_accuracy", "low": low["correct_3way"].mean(), "high": high["correct_3way"].mean(), "z": z, "p_two_sided": p})

    for col in GROUNDING_FAILURES + REASONING_FAILURES:
        l = low[col].dropna().astype(float)
        h = high[col].dropna().astype(float)
        z, p = proportion_z_test(l.mean(), len(l), h.mean(), len(h))
        rows.append({"metric": col, "low": l.mean(), "high": h.mean(), "z": z, "p_two_sided": p})

    cols = GROUNDING_FAILURES + REASONING_FAILURES
    low_any = (low[cols].fillna(0).sum(axis=1) > 0).astype(int)
    high_any = (high[cols].fillna(0).sum(axis=1) > 0).astype(int)
    z, p = proportion_z_test(low_any.mean(), len(low_any), high_any.mean(), len(high_any))
    rows.append({"metric": "any_output_failure", "low": low_any.mean(), "high": high_any.mean(), "z": z, "p_two_sided": p})

    return pd.DataFrame(rows)


def fmt(x: float, digits: int = 3) -> str:
    if pd.isna(x):
        return "n/a"
    return f"{x:.{digits}f}"


def df_to_md(df: pd.DataFrame, digits: int = 3) -> str:
    def cell(v):
        if isinstance(v, float):
            if math.isnan(v):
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


def write_report(df: pd.DataFrame, intrinsic: pd.DataFrame, acc: pd.DataFrame, fail: pd.DataFrame, nei: pd.DataFrame, tests: pd.DataFrame) -> None:
    lines: list[str] = []
    p = lines.append

    p("# Ambiguity-stratified analysis report")
    p("")
    p(f"Slice: FEVER 300-claim sample. Rows merged: **{len(df)}**.")
    p("")
    p(f"Tertile cut points on S_int: q33={fmt(df.attrs['q33'])}, q66={fmt(df.attrs['q66'])}.")
    p("")

    p("## Section 4.2 — Intrinsic ambiguity in the benchmark inputs")
    p("")
    p("Per-dimension and aggregate intrinsic ambiguity:")
    p("")
    p(df_to_md(intrinsic))
    p("")
    p(f"- Aggregate S_int: mean={fmt(df['S_int'].mean())}, median={fmt(df['S_int'].median())}, std={fmt(df['S_int'].std())}.")
    p(f"- Fraction of claims with S_int > 0.40: {fmt((df['S_int']>0.40).mean())}.")
    p(f"- Fraction of claims with S_int > 0.50: {fmt((df['S_int']>0.50).mean())}.")
    p(f"- Temporal underspecification mean: {fmt(df['temporal_underspecification'].mean())} (median {fmt(df['temporal_underspecification'].median())}).")
    p(f"- Vagueness mean: {fmt(df['vagueness'].mean())}; lexical polysemy mean: {fmt(df['polysemy'].mean())}.")
    p(f"- Geographic underspecification mean: {fmt(df['geo_underspecification'].mean())}.")
    p("")
    p("Gold-label decomposition by ambiguity (sanity check that NEI items are more ambiguous):")
    p("")
    p(df_to_md(nei))
    p("")

    p("## Section 4.3 — Standard accuracy across ambiguity strata")
    p("")
    p("Two reading strategies for the model's continuous veracity score:")
    p(f"- **binary**: score>=0.5 -> SUPPORTS, else REFUTES; accuracy computed only on SUPPORTS/REFUTES gold items (NEI excluded).")
    p(f"- **3-way**: score>={PRIMARY_PROB_HIGH} -> SUPPORTS, score<={PRIMARY_PROB_LOW} -> REFUTES, else NOT ENOUGH INFO; accuracy computed against the 3-class gold label.")
    p("")
    p(df_to_md(acc))
    p("")
    p("Low-vs-high tests (two-proportion z, two-sided):")
    p("")
    p(df_to_md(tests))
    p("")

    p("## Section 4.4 — Output failures across ambiguity strata")
    p("")
    p("Mean failure rates (1 = failure flagged by the LLM-judge metric):")
    p("")
    p(df_to_md(fail))
    p("")

    (OUT_DIR / "summary_report.md").write_text("\n".join(lines))


def main() -> None:
    data = load_inputs()
    df = merge_all(data)
    df = assign_stratum(df)
    df = add_predictions(df)

    intrinsic = intrinsic_summary(df)
    acc = accuracy_table(df)
    fail = failure_table(df)
    nei = nei_breakdown(df)
    tests = low_vs_high_tests(df)

    df.to_csv(OUT_DIR / "merged_per_claim.csv", index=False)
    intrinsic.to_csv(OUT_DIR / "intrinsic_ambiguity_summary.csv", index=False)
    acc.to_csv(OUT_DIR / "accuracy_by_stratum.csv", index=False)
    fail.to_csv(OUT_DIR / "output_failures_by_stratum.csv", index=False)
    nei.to_csv(OUT_DIR / "nei_ambiguity_breakdown.csv", index=False)
    tests.to_csv(OUT_DIR / "low_vs_high_tests.csv", index=False)
    write_report(df, intrinsic, acc, fail, nei, tests)

    print("== intrinsic ambiguity ==")
    print(intrinsic.to_string(index=False))
    print()
    print("== accuracy by stratum ==")
    print(acc.to_string(index=False))
    print()
    print("== output failures by stratum ==")
    print(fail.to_string(index=False))
    print()
    print("== gold-label / ambiguity breakdown ==")
    print(nei.to_string(index=False))
    print()
    print("== low vs high tests ==")
    print(tests.to_string(index=False))
    print()
    print(f"Wrote results to {OUT_DIR}")


if __name__ == "__main__":
    main()
