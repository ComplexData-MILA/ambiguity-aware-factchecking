"""Two-axis (claim + evidence) ambiguity-stratified analysis.

Implements the two-stage evaluation protocol from the position paper, with
intrinsic ambiguity decomposed into a claim axis and an evidence axis:

  Claim-side intrinsic ambiguity  S_int^c  : mean of 4 claim dims
      (lexical polysemy, vagueness, temporal underspecification, geo underspecification).
  Evidence-side intrinsic ambiguity S_int^e: mean over the *measured* evidence dims
      (evidence_contradiction, evidence_gaps_num, evidence_timeliness_num).

Stage 2 metrics (accuracy, abstention, output-layer failure rates) are then
conditioned on each axis individually and on the joint (claim x evidence) grid.

Inputs (data/experiments/):
  - fever_claims_slice_300_claim_ambiguity.csv
  - fever_claims_slice_300_evidence_ambiguity.csv
  - fever_claims_slice_300_grounding_ambiguity.csv
  - fever_claims_slice_300_reasoning_ambiguity.csv

Outputs (results/):
  - merged_per_claim.csv
  - intrinsic_ambiguity_summary.csv
  - claim_dim_distributions.csv
  - evidence_dim_distributions.csv
  - correlation_7x7.csv
  - accuracy_by_claim_stratum.csv
  - accuracy_by_evidence_stratum.csv
  - joint_stratum_grid.csv
  - output_failures_by_claim_stratum.csv
  - output_failures_by_evidence_stratum.csv
  - low_vs_high_tests_claim.csv
  - low_vs_high_tests_evidence.csv
  - summary_report.md
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
EXP_DIR = REPO / "data" / "experiments"

# Per-dataset input files (relative to EXP_DIR) and output subdir under results/.
# The four ambiguity CSVs share a "claim" merge key across datasets; only the
# file naming/location differs. Add a new dataset by adding an entry here.
DATASETS: dict[str, dict[str, object]] = {
    "covidfact": {
        "out": "covidfact",
        "files": {d: f"covidfact/covidfact_claims_full_{d}_ambiguity.csv"
                  for d in ("claim", "evidence", "grounding", "reasoning")},
    },
    "fever_slice_300": {
        "out": "fever_slice_300",
        "files": {d: f"fever_slice_300/fever_claims_slice_300_{d}_ambiguity.csv"
                  for d in ("claim", "evidence", "grounding", "reasoning")},
    },
    "fever_4000": {
        "out": "fever_4000",
        "files": {d: f"fever_4000/fever_claims_slice_4000_{d}_ambiguity.csv"
                  for d in ("claim", "evidence", "grounding", "reasoning")},
    },
    # SciNLP: the combined (deduped, all-splits) 937-claim relation set.
    "scinlp": {
        "out": "scinlp",
        "files": {d: f"scinlp/combined/scinlp_{d}_ambiguity_all.csv"
                  for d in ("claim", "evidence", "grounding", "reasoning")},
    },
    "faviq": {
        "out": "faviq",
        "files": {d: f"faviq/faviq_claims_slice_1000_{d}_ambiguity.csv"
                  for d in ("claim", "evidence", "grounding", "reasoning")},
    },
}

# Output dir; set per-dataset in main(). Defaults to results/ root for
# backward compatibility with direct/legacy invocations.
OUT_DIR = REPO / "results"

CLAIM_DIMS = ["polysemy", "vagueness", "temporal_underspecification", "geo_underspecification"]

EVIDENCE_GAPS_MAP = {"low": 0.0, "moderate": 0.5, "medium": 0.5, "high": 1.0, "critical": 1.0}
EVIDENCE_TIMELINESS_MAP = {"low": 0.0, "moderate": 0.5, "medium": 0.5, "high": 1.0}
EVIDENCE_NUMERIC_DIMS = ["evidence_contradiction", "evidence_gaps_num", "evidence_timeliness_num"]

GROUNDING_FAILURES = ["false_attribution", "instruction_ambiguity"]
REASONING_FAILURES = [
    "ambiguity_awareness_failure",
    "evidence_reasoning_failure",
    "internal_contradiction",
    "temporal_reasoning_failure",
]
ALL_FAILURES = GROUNDING_FAILURES + REASONING_FAILURES

PRED_LOW_CUT = 0.3
PRED_HIGH_CUT = 0.7


# ---------- I/O ---------- #

def _read_dedup(path: Path) -> pd.DataFrame:
    """Read a CSV, dropping duplicate columns (SciNLP combined files carry a
    prepended dataset/split alongside the original per-split dataset/split)."""
    df = pd.read_csv(path)
    return df.loc[:, ~df.columns.duplicated()]


def load_inputs(dataset: str = "covidfact") -> dict[str, pd.DataFrame]:
    if dataset not in DATASETS:
        raise SystemExit(f"Unknown dataset {dataset!r}. Choices: {', '.join(DATASETS)}")
    files = DATASETS[dataset]["files"]  # type: ignore[index]
    out: dict[str, pd.DataFrame] = {}
    for stage, rel in files.items():  # type: ignore[union-attr]
        path = EXP_DIR / rel
        if not path.exists():
            raise SystemExit(f"Missing input for {dataset}/{stage}: {path}")
        out[stage] = _read_dedup(path)
    return out


def normalize_label(label: object) -> str:
    if pd.isna(label):
        return "MISSING"
    val = str(label).strip().upper().replace("_", " ").replace("-", " ")
    if val in {"SUPPORTED", "SUPPORT", "SUPPORTS", "TRUE"}:
        return "SUPPORTS"
    if val in {"REFUTED", "REFUTE", "REFUTES", "FALSE"}:
        return "REFUTES"
    if val in {"NOT ENOUGH INFO", "NEI", "UNKNOWN"}:
        return "NOT ENOUGH INFO"
    return val


def normalize_labels(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    if "label" not in df.columns:
        df["label"] = "MISSING"
    df["label"] = df["label"].apply(normalize_label)
    return df


def infer_slice_name(df: pd.DataFrame) -> str:
    if "dataset" in df.columns:
        vals = df["dataset"].dropna().astype(str).str.strip().unique()
        if len(vals) == 1:
            return vals[0]
    return "analysis sample"


def numeric_evidence(ev: pd.DataFrame) -> pd.DataFrame:
    ev = ev.copy()
    ev["evidence_gaps_num"] = (
        ev["evidence_gaps"].astype(str).str.strip().str.lower().map(EVIDENCE_GAPS_MAP)
    )
    # Original column is misspelled "evidence_timlines"; expose a corrected alias.
    ev["evidence_timeliness_num"] = (
        ev["evidence_timlines"].astype(str).str.strip().str.lower().map(EVIDENCE_TIMELINESS_MAP)
    )
    ev["evidence_contradiction"] = pd.to_numeric(ev["evidence_contradiction"], errors="coerce")
    return ev


def coerce_numeric(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    df = df.copy()
    for col in cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def ensure_columns(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    df = df.copy()
    for col in cols:
        if col not in df.columns:
            df[col] = np.nan
    return df


# ---------- Aggregation ---------- #

def aggregate_intrinsic(claim: pd.DataFrame, ev: pd.DataFrame) -> pd.DataFrame:
    """Compute S_int^c (claim-side) and S_int^e (evidence-side, mean over measured dims)."""
    out = claim.merge(
        ev[["claim"] + EVIDENCE_NUMERIC_DIMS + ["evidence_gaps", "evidence_timlines"]],
        on="claim",
        how="left",
    )
    out["S_int_claim"] = out[CLAIM_DIMS].mean(axis=1)
    # S_int^e averages over the dims that are non-missing for that claim. When all three
    # are missing (no labeled evidence at all) S_int^e is NaN.
    out["S_int_evidence"] = out[EVIDENCE_NUMERIC_DIMS].mean(axis=1, skipna=True)
    # Keep the legacy 4-claim aggregate around for backwards-compatibility with the old report.
    out["S_int"] = out["S_int_claim"]
    return out


def merge_outputs(intrinsic: pd.DataFrame, gr: pd.DataFrame, rs: pd.DataFrame) -> pd.DataFrame:
    gr = coerce_numeric(gr, GROUNDING_FAILURES + ["n_citations", "phantom_count"])
    gr = ensure_columns(gr, ["claim"] + GROUNDING_FAILURES + ["n_citations", "phantom_count"])
    rs = coerce_numeric(rs, REASONING_FAILURES + ["veracity_score"])
    rs = ensure_columns(rs, ["claim", "veracity_score"] + REASONING_FAILURES)
    df = intrinsic.merge(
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


# ---------- Strata ---------- #

def tertile_label(s: pd.Series) -> tuple[pd.Series, float, float]:
    valid = s.dropna()
    if len(valid) == 0:
        return pd.Series(["unknown"] * len(s), index=s.index), float("nan"), float("nan")
    q33 = valid.quantile(1 / 3)
    q66 = valid.quantile(2 / 3)

    def label(x: float) -> str:
        if pd.isna(x):
            return "unknown"
        if x <= q33:
            return "low"
        if x >= q66:
            return "high"
        return "mid"

    return s.apply(label), q33, q66


def assign_strata(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["claim_stratum"], q33c, q66c = tertile_label(df["S_int_claim"])
    df["evidence_stratum"], q33e, q66e = tertile_label(df["evidence_contradiction"])
    df.attrs["claim_q33"] = q33c
    df.attrs["claim_q66"] = q66c
    df.attrs["evidence_q33"] = q33e
    df.attrs["evidence_q66"] = q66e
    return df


# ---------- Predictions ---------- #

def predicted_3way(score: float) -> str:
    if pd.isna(score):
        return "MISSING"
    if score >= PRED_HIGH_CUT:
        return "SUPPORTS"
    if score <= PRED_LOW_CUT:
        return "REFUTES"
    return "NOT ENOUGH INFO"


def add_predictions(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["pred_binary"] = np.where(df["veracity_score"] >= 0.5, "SUPPORTS", "REFUTES")
    df["pred_3way"] = df["veracity_score"].apply(predicted_3way)
    df["correct_binary_supref"] = (
        ((df["label"] == "SUPPORTS") & (df["pred_binary"] == "SUPPORTS"))
        | ((df["label"] == "REFUTES") & (df["pred_binary"] == "REFUTES"))
    )
    df["correct_3way"] = df["pred_3way"] == df["label"]
    return df


# ---------- Tables ---------- #

def per_dim_summary(df: pd.DataFrame, dims: list[str], label: str) -> pd.DataFrame:
    rows = []
    for col in dims:
        s = df[col].dropna()
        rows.append({
            "axis": label,
            "dimension": col,
            "n": int(s.shape[0]),
            "mean": s.mean() if len(s) else float("nan"),
            "median": s.median() if len(s) else float("nan"),
            "std": s.std() if len(s) else float("nan"),
            "p25": s.quantile(0.25) if len(s) else float("nan"),
            "p75": s.quantile(0.75) if len(s) else float("nan"),
            "frac_gt_0.40": (s > 0.40).mean() if len(s) else float("nan"),
            "frac_gt_0.50": (s > 0.50).mean() if len(s) else float("nan"),
        })
    return pd.DataFrame(rows)


def categorical_distribution(df: pd.DataFrame, col: str) -> pd.DataFrame:
    counts = df[col].fillna("missing").value_counts()
    out = counts.rename_axis("value").reset_index(name="n")
    out["fraction"] = out["n"] / out["n"].sum()
    out.insert(0, "dimension", col)
    return out


def accuracy_table(df: pd.DataFrame, axis_col: str, axis_name: str) -> pd.DataFrame:
    rows = []
    strata = ["full", "low", "mid", "high", "unknown"]
    for stratum in strata:
        subset = df if stratum == "full" else df[df[axis_col] == stratum]
        sup_ref = subset[subset["label"].isin(["SUPPORTS", "REFUTES"])]
        rows.append({
            "axis": axis_name,
            "stratum": stratum,
            "n_total": len(subset),
            "n_sup_ref": len(sup_ref),
            "n_nei": int((subset["label"] == "NOT ENOUGH INFO").sum()),
            "binary_acc_supref": sup_ref["correct_binary_supref"].mean() if len(sup_ref) else float("nan"),
            "three_way_acc": subset["correct_3way"].mean() if len(subset) else float("nan"),
            "abstention_rate": (subset["pred_3way"] == "NOT ENOUGH INFO").mean() if len(subset) else float("nan"),
            "S_int_claim_mean": subset["S_int_claim"].mean() if len(subset) else float("nan"),
            "S_int_evidence_mean": subset["S_int_evidence"].mean(skipna=True) if len(subset) else float("nan"),
            "evidence_contradiction_mean": subset["evidence_contradiction"].mean(skipna=True) if len(subset) else float("nan"),
        })
    return pd.DataFrame(rows)


def failure_table(df: pd.DataFrame, axis_col: str, axis_name: str) -> pd.DataFrame:
    rows = []
    for stratum in ["full", "low", "mid", "high", "unknown"]:
        subset = df if stratum == "full" else df[df[axis_col] == stratum]
        row = {"axis": axis_name, "stratum": stratum, "n": len(subset)}
        for col in ALL_FAILURES:
            row[col] = subset[col].mean(skipna=True) if len(subset) else float("nan")
        any_fail = (subset[ALL_FAILURES].fillna(0).astype(float).sum(axis=1) > 0)
        row["any_output_failure"] = any_fail.mean() if len(subset) else float("nan")
        rows.append(row)
    return pd.DataFrame(rows)


def joint_grid(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for c in ["low", "mid", "high"]:
        for e in ["low", "mid", "high", "unknown"]:
            cell = df[(df["claim_stratum"] == c) & (df["evidence_stratum"] == e)]
            if len(cell) == 0:
                continue
            sup_ref = cell[cell["label"].isin(["SUPPORTS", "REFUTES"])]
            row = {
                "claim_stratum": c,
                "evidence_stratum": e,
                "n": len(cell),
                "n_sup_ref": len(sup_ref),
                "binary_acc_supref": sup_ref["correct_binary_supref"].mean() if len(sup_ref) else float("nan"),
                "three_way_acc": cell["correct_3way"].mean(),
                "abstention_rate": (cell["pred_3way"] == "NOT ENOUGH INFO").mean(),
                "S_int_claim_mean": cell["S_int_claim"].mean(),
                "evidence_contradiction_mean": cell["evidence_contradiction"].mean(skipna=True),
            }
            for col in ALL_FAILURES:
                row[col] = cell[col].mean(skipna=True)
            row["any_output_failure"] = (cell[ALL_FAILURES].fillna(0).sum(axis=1) > 0).mean()
            rows.append(row)
    return pd.DataFrame(rows)


def correlation_matrix(df: pd.DataFrame) -> pd.DataFrame:
    cols = CLAIM_DIMS + EVIDENCE_NUMERIC_DIMS
    return df[cols].corr().round(3)


def proportion_z_test(p1: float, n1: int, p2: float, n2: int) -> tuple[float, float]:
    if n1 == 0 or n2 == 0 or pd.isna(p1) or pd.isna(p2):
        return float("nan"), float("nan")
    p_pool = (p1 * n1 + p2 * n2) / (n1 + n2)
    denom = math.sqrt(p_pool * (1 - p_pool) * (1 / n1 + 1 / n2))
    if denom == 0:
        return 0.0, 1.0
    z = (p1 - p2) / denom
    p = 2 * (1 - 0.5 * (1 + math.erf(abs(z) / math.sqrt(2))))
    return z, p


def low_vs_high_tests(df: pd.DataFrame, axis_col: str, axis_name: str) -> pd.DataFrame:
    low = df[df[axis_col] == "low"]
    high = df[df[axis_col] == "high"]
    rows: list[dict] = []

    low_sr = low[low["label"].isin(["SUPPORTS", "REFUTES"])]
    high_sr = high[high["label"].isin(["SUPPORTS", "REFUTES"])]
    z, p = proportion_z_test(
        low_sr["correct_binary_supref"].mean(),
        len(low_sr),
        high_sr["correct_binary_supref"].mean(),
        len(high_sr),
    )
    rows.append({
        "axis": axis_name,
        "metric": "binary_accuracy_supref",
        "low": low_sr["correct_binary_supref"].mean(),
        "high": high_sr["correct_binary_supref"].mean(),
        "z": z,
        "p_two_sided": p,
    })

    z, p = proportion_z_test(low["correct_3way"].mean(), len(low), high["correct_3way"].mean(), len(high))
    rows.append({
        "axis": axis_name,
        "metric": "three_way_accuracy",
        "low": low["correct_3way"].mean(),
        "high": high["correct_3way"].mean(),
        "z": z,
        "p_two_sided": p,
    })

    z, p = proportion_z_test(
        (low["pred_3way"] == "NOT ENOUGH INFO").mean(),
        len(low),
        (high["pred_3way"] == "NOT ENOUGH INFO").mean(),
        len(high),
    )
    rows.append({
        "axis": axis_name,
        "metric": "abstention_rate",
        "low": (low["pred_3way"] == "NOT ENOUGH INFO").mean(),
        "high": (high["pred_3way"] == "NOT ENOUGH INFO").mean(),
        "z": z,
        "p_two_sided": p,
    })

    for col in ALL_FAILURES:
        l = low[col].dropna().astype(float)
        h = high[col].dropna().astype(float)
        z, p = proportion_z_test(l.mean(), len(l), h.mean(), len(h))
        rows.append({"axis": axis_name, "metric": col, "low": l.mean(), "high": h.mean(), "z": z, "p_two_sided": p})

    cols = ALL_FAILURES
    low_any = (low[cols].fillna(0).sum(axis=1) > 0).astype(int)
    high_any = (high[cols].fillna(0).sum(axis=1) > 0).astype(int)
    z, p = proportion_z_test(low_any.mean(), len(low_any), high_any.mean(), len(high_any))
    rows.append({"axis": axis_name, "metric": "any_output_failure", "low": low_any.mean(), "high": high_any.mean(), "z": z, "p_two_sided": p})

    return pd.DataFrame(rows)


def chi_square_and_cramers_v(ct: pd.DataFrame) -> tuple[float, float]:
    observed = ct.to_numpy(dtype=float)
    n = observed.sum()
    if n == 0 or observed.shape[0] < 2 or observed.shape[1] < 2:
        return float("nan"), float("nan")
    row_sums = observed.sum(axis=1, keepdims=True)
    col_sums = observed.sum(axis=0, keepdims=True)
    expected = row_sums @ col_sums / n
    mask = expected > 0
    chi2 = ((observed - expected) ** 2 / np.where(mask, expected, np.nan))
    chi2 = np.nansum(chi2)
    k = min(observed.shape[0] - 1, observed.shape[1] - 1)
    if k <= 0:
        return chi2, float("nan")
    cramers_v = math.sqrt((chi2 / n) / k)
    return chi2, cramers_v


def ambiguity_vs_labels_tables(
    df: pd.DataFrame, include_unknown: bool = False
) -> tuple[pd.DataFrame, pd.DataFrame]:
    valid = df[df["label"] != "MISSING"].copy()
    labels = sorted(valid["label"].dropna().unique().tolist())

    rows: list[dict[str, object]] = []
    for label in labels:
        sub = valid[valid["label"] == label]
        rows.append({
            "label": label,
            "n": len(sub),
            "S_int_claim_mean": sub["S_int_claim"].mean(),
            "S_int_evidence_mean": sub["S_int_evidence"].mean(skipna=True),
            "evidence_contradiction_mean": sub["evidence_contradiction"].mean(skipna=True),
        })
    by_label = pd.DataFrame(rows)

    assoc_rows: list[dict[str, object]] = []
    for axis_col, axis_name in [("claim_stratum", "claim"), ("evidence_stratum", "evidence")]:
        axis_df = valid
        n_excluded = 0
        if axis_name == "evidence" and not include_unknown:
            unknown_mask = axis_df[axis_col] == "unknown"
            n_excluded = int(unknown_mask.sum())
            axis_df = axis_df.loc[~unknown_mask]
        ct = pd.crosstab(axis_df["label"], axis_df[axis_col])
        chi2, v = chi_square_and_cramers_v(ct)
        assoc_rows.append({
            "axis": axis_name,
            "n": int(ct.to_numpy().sum()),
            "n_excluded": n_excluded,
            "labels": len(ct.index),
            "strata": len(ct.columns),
            "chi2": chi2,
            "cramers_v": v,
        })
    association = pd.DataFrame(assoc_rows)
    return by_label, association


def accuracy_vs_failures_table(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for metric in ALL_FAILURES + ["any_output_failure"]:
        if metric == "any_output_failure":
            failed = (df[ALL_FAILURES].fillna(0).astype(float).sum(axis=1) > 0)
        else:
            failed = pd.to_numeric(df[metric], errors="coerce").fillna(0) > 0
        ok = ~failed
        failed_df = df[failed]
        ok_df = df[ok]
        failed_sr = failed_df[failed_df["label"].isin(["SUPPORTS", "REFUTES"])]
        ok_sr = ok_df[ok_df["label"].isin(["SUPPORTS", "REFUTES"])]
        rows.append({
            "failure_metric": metric,
            "n_failed": int(failed.sum()),
            "n_not_failed": int(ok.sum()),
            "three_way_acc_failed": failed_df["correct_3way"].mean() if len(failed_df) else float("nan"),
            "three_way_acc_not_failed": ok_df["correct_3way"].mean() if len(ok_df) else float("nan"),
            "binary_acc_supref_failed": failed_sr["correct_binary_supref"].mean() if len(failed_sr) else float("nan"),
            "binary_acc_supref_not_failed": ok_sr["correct_binary_supref"].mean() if len(ok_sr) else float("nan"),
        })
    return pd.DataFrame(rows)


def correct_answer_wrong_reasoning_table(df: pd.DataFrame) -> pd.DataFrame:
    correct = df[(df["correct_3way"] == True) & (df["label"] != "MISSING")].copy()  # noqa: E712
    n_correct = len(correct)
    rows = []
    for metric in ["evidence_reasoning_failure", "internal_contradiction", "temporal_reasoning_failure"]:
        flagged = (pd.to_numeric(correct[metric], errors="coerce").fillna(0) > 0)
        rows.append({
            "metric": metric,
            "n_correct_outputs": n_correct,
            "n_with_failure": int(flagged.sum()),
            "fraction_with_failure": (flagged.mean() if n_correct else float("nan")),
        })
    return pd.DataFrame(rows)


# ---------- Reporting ---------- #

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


def write_report(
    df: pd.DataFrame,
    slice_name: str,
    claim_summary: pd.DataFrame,
    evidence_summary: pd.DataFrame,
    gaps_dist: pd.DataFrame,
    tim_dist: pd.DataFrame,
    corr: pd.DataFrame,
    acc_claim: pd.DataFrame,
    acc_evidence: pd.DataFrame,
    grid: pd.DataFrame,
    fail_claim: pd.DataFrame,
    fail_evidence: pd.DataFrame,
    tests_claim: pd.DataFrame,
    tests_evidence: pd.DataFrame,
    ambiguity_by_label: pd.DataFrame,
    ambiguity_label_association: pd.DataFrame,
    acc_vs_failures: pd.DataFrame,
    correct_wrong_reasoning: pd.DataFrame,
) -> None:
    p = []
    add = p.append
    add("# Two-axis ambiguity-stratified analysis")
    add("")
    add(f"Slice: {slice_name}. Rows merged: **{len(df)}**.")
    add("")
    add(
        "Claim-axis tertile cuts on $S_{int}^{c}$: "
        f"q33={fmt(df.attrs['claim_q33'])}, q66={fmt(df.attrs['claim_q66'])}.  "
        "Evidence-axis tertile cuts on `evidence_contradiction`: "
        f"q33={fmt(df.attrs['evidence_q33'])}, q66={fmt(df.attrs['evidence_q66'])}."
    )
    add("")
    add(
        f"Evidence-side coverage: contradiction available on {df['evidence_contradiction'].notna().sum()}/{len(df)}; "
        f"timeliness numeric on {df['evidence_timeliness_num'].notna().sum()}/{len(df)}; "
        f"gaps numeric on {df['evidence_gaps_num'].notna().sum()}/{len(df)}."
    )
    add("")

    add("## Intrinsic ambiguity, two-axis profile")
    add("")
    add("### Claim-side dimensions and aggregate $S_{int}^{c}$")
    add("")
    add(df_to_md(claim_summary))
    add("")
    add("### Evidence-side dimensions and aggregate $S_{int}^{e}$")
    add("")
    add(df_to_md(evidence_summary))
    add("")
    add("Categorical distributions of qualitative evidence dimensions:")
    add("")
    add("**evidence_gaps**:")
    add("")
    add(df_to_md(gaps_dist))
    add("")
    add("**evidence_timeliness**:")
    add("")
    add(df_to_md(tim_dist))
    add("")
    add("Cross-dimension Pearson correlation (4 claim + 3 evidence):")
    add("")
    add(df_to_md(corr.reset_index().rename(columns={"index": "dim"})))
    add("")

    add("## Stage 2 conditional on the claim axis")
    add("")
    add("Accuracy and abstention by claim-stratum:")
    add("")
    add(df_to_md(acc_claim))
    add("")
    add("Output failures by claim-stratum:")
    add("")
    add(df_to_md(fail_claim))
    add("")
    add("Low-vs-high tests on the claim axis (two-proportion z, two-sided):")
    add("")
    add(df_to_md(tests_claim))
    add("")

    add("## Stage 2 conditional on the evidence axis (evidence_contradiction)")
    add("")
    add("Accuracy and abstention by evidence-stratum:")
    add("")
    add(df_to_md(acc_evidence))
    add("")
    add("Output failures by evidence-stratum:")
    add("")
    add(df_to_md(fail_evidence))
    add("")
    add("Low-vs-high tests on the evidence axis (two-proportion z, two-sided):")
    add("")
    add(df_to_md(tests_evidence))
    add("")

    add("## Joint stratification grid (claim x evidence)")
    add("")
    add(df_to_md(grid))
    add("")

    add("## Ambiguity versus gold labels")
    add("")
    labels_present = sorted(df[df["label"] != "MISSING"]["label"].unique().tolist())
    add(f"Labels present in this dataset: {', '.join(labels_present) if labels_present else 'none'}.")
    add("")
    add("Ambiguity means by gold label:")
    add("")
    add(df_to_md(ambiguity_by_label))
    add("")
    add("Association between ambiguity strata and labels (chi-square + Cramer's V):")
    add("")
    add(df_to_md(ambiguity_label_association))
    add("")

    add("## Accuracy versus diagnostic failures")
    add("")
    add("Accuracy split by whether each diagnostic failure is present:")
    add("")
    add(df_to_md(acc_vs_failures))
    add("")

    add("## Correct-answer, wrong-reasoning analysis")
    add("")
    add("Among outputs with correct labels, prevalence of reasoning failures:")
    add("")
    add(df_to_md(correct_wrong_reasoning))
    add("")

    (OUT_DIR / "summary_report.md").write_text("\n".join(p))


# ---------- Main ---------- #

def main() -> None:
    global OUT_DIR
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset",
        default="covidfact",
        choices=sorted(DATASETS),
        help="Which dataset's ambiguity outputs to analyze (writes to results/<dataset>/).",
    )
    args = parser.parse_args()

    OUT_DIR = REPO / "results" / str(DATASETS[args.dataset]["out"])
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    data = load_inputs(args.dataset)
    ev = numeric_evidence(data["evidence"])
    intrinsic = aggregate_intrinsic(data["claim"], ev)
    df = merge_outputs(intrinsic, data["grounding"], data["reasoning"])
    df = normalize_labels(df)
    df = assign_strata(df)
    df = add_predictions(df)
    slice_name = infer_slice_name(df)

    claim_summary = per_dim_summary(df, CLAIM_DIMS + ["S_int_claim"], axis_label := "claim")
    evidence_summary = per_dim_summary(df, EVIDENCE_NUMERIC_DIMS + ["S_int_evidence"], "evidence")
    gaps_dist = categorical_distribution(df, "evidence_gaps")
    tim_dist = categorical_distribution(df, "evidence_timlines")
    corr = correlation_matrix(df)

    acc_claim = accuracy_table(df, "claim_stratum", "claim")
    acc_evidence = accuracy_table(df, "evidence_stratum", "evidence")
    grid = joint_grid(df)
    fail_claim = failure_table(df, "claim_stratum", "claim")
    fail_evidence = failure_table(df, "evidence_stratum", "evidence")
    tests_claim = low_vs_high_tests(df, "claim_stratum", "claim")
    tests_evidence = low_vs_high_tests(df, "evidence_stratum", "evidence")
    ambiguity_by_label, ambiguity_label_association = ambiguity_vs_labels_tables(df)
    acc_vs_failures = accuracy_vs_failures_table(df)
    correct_wrong_reasoning = correct_answer_wrong_reasoning_table(df)

    df.to_csv(OUT_DIR / "merged_per_claim.csv", index=False)
    pd.concat([claim_summary, evidence_summary], ignore_index=True).to_csv(
        OUT_DIR / "intrinsic_ambiguity_summary.csv", index=False
    )
    claim_summary.to_csv(OUT_DIR / "claim_dim_distributions.csv", index=False)
    evidence_summary.to_csv(OUT_DIR / "evidence_dim_distributions.csv", index=False)
    pd.concat([gaps_dist, tim_dist], ignore_index=True).to_csv(
        OUT_DIR / "evidence_categorical_distributions.csv", index=False
    )
    corr.to_csv(OUT_DIR / "correlation_7x7.csv")
    acc_claim.to_csv(OUT_DIR / "accuracy_by_claim_stratum.csv", index=False)
    acc_evidence.to_csv(OUT_DIR / "accuracy_by_evidence_stratum.csv", index=False)
    grid.to_csv(OUT_DIR / "joint_stratum_grid.csv", index=False)
    fail_claim.to_csv(OUT_DIR / "output_failures_by_claim_stratum.csv", index=False)
    fail_evidence.to_csv(OUT_DIR / "output_failures_by_evidence_stratum.csv", index=False)
    tests_claim.to_csv(OUT_DIR / "low_vs_high_tests_claim.csv", index=False)
    tests_evidence.to_csv(OUT_DIR / "low_vs_high_tests_evidence.csv", index=False)
    ambiguity_by_label.to_csv(OUT_DIR / "ambiguity_by_label.csv", index=False)
    ambiguity_label_association.to_csv(OUT_DIR / "ambiguity_label_association.csv", index=False)
    acc_vs_failures.to_csv(OUT_DIR / "accuracy_vs_failures.csv", index=False)
    correct_wrong_reasoning.to_csv(OUT_DIR / "correct_answer_wrong_reasoning.csv", index=False)

    write_report(
        df,
        slice_name,
        claim_summary,
        evidence_summary,
        gaps_dist,
        tim_dist,
        corr,
        acc_claim,
        acc_evidence,
        grid,
        fail_claim,
        fail_evidence,
        tests_claim,
        tests_evidence,
        ambiguity_by_label,
        ambiguity_label_association,
        acc_vs_failures,
        correct_wrong_reasoning,
    )

    print("== claim-side ==")
    print(claim_summary.to_string(index=False))
    print()
    print("== evidence-side ==")
    print(evidence_summary.to_string(index=False))
    print()
    print("== correlation 7x7 ==")
    print(corr.to_string())
    print()
    print("== accuracy by claim stratum ==")
    print(acc_claim.to_string(index=False))
    print()
    print("== accuracy by evidence stratum ==")
    print(acc_evidence.to_string(index=False))
    print()
    print("== joint grid ==")
    print(grid.to_string(index=False))
    print()
    print("== low-vs-high (claim) ==")
    print(tests_claim.to_string(index=False))
    print()
    print("== low-vs-high (evidence) ==")
    print(tests_evidence.to_string(index=False))
    print()
    print("== ambiguity vs labels ==")
    print(ambiguity_by_label.to_string(index=False))
    print()
    print("== label association (strata vs labels) ==")
    print(ambiguity_label_association.to_string(index=False))
    print()
    print("== accuracy vs failures ==")
    print(acc_vs_failures.to_string(index=False))
    print()
    print("== correct-answer wrong-reasoning ==")
    print(correct_wrong_reasoning.to_string(index=False))
    print()
    print(f"Wrote results to {OUT_DIR}")


if __name__ == "__main__":
    main()
