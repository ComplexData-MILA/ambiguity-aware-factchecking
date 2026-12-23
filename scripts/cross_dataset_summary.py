"""Cross-dataset comparison for the SAFE-FC analysis section.

Aggregates the per-dataset outputs of analyze_ambiguity_with_evidence.py into
cross-dataset tables:
  - claim-side (4 dims) + S_int^c means
  - evidence-side (3 dims) + S_int^e means and coverage
  - output-failure rates (6 dims + any)
  - accuracy / abstention (overall + low vs high ambiguity strata)
  - ambiguity vs. gold-label association (chi2, Cramer's V)

Datasets with full pipeline output (fever_4000, covidfact, scinlp, faviq) are
read from results/<dataset>/. FaVIQ is the stratified 979-claim slice
(1000 sampled; 21 never settled server-side in veracity).
Writes tables to results/cross_dataset/ and prints them.
"""
from __future__ import annotations

from pathlib import Path
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
RES = REPO / "results"
OUT = RES / "cross_dataset"
OUT.mkdir(parents=True, exist_ok=True)

CLAIM_DIMS = ["polysemy", "vagueness", "temporal_underspecification", "geo_underspecification"]
FAILURES = ["false_attribution", "instruction_ambiguity", "ambiguity_awareness_failure",
            "evidence_reasoning_failure", "internal_contradiction", "temporal_reasoning_failure"]

# datasets with full analysis outputs, display order + label
FULL = [("fever_4000", "FEVER-4000"), ("covidfact", "COVIDFact"), ("scinlp", "SciNLP"),
        ("faviq", "FaVIQ-1000")]


def _merged(ds: str) -> pd.DataFrame:
    return pd.read_csv(RES / ds / "merged_per_claim.csv")


def claim_profile() -> pd.DataFrame:
    rows = []
    for ds, name in FULL:
        df = _merged(ds)
        row = {"dataset": name, "n": len(df)}
        for d in CLAIM_DIMS:
            row[d] = df[d].mean()
        row["S_int_claim"] = df["S_int_claim"].mean()
        rows.append(row)
    return pd.DataFrame(rows)


def evidence_profile() -> pd.DataFrame:
    rows = []
    for ds, name in FULL:
        df = _merged(ds)
        n = len(df)
        rows.append({
            "dataset": name, "n": n,
            "evidence_contradiction_mean": df["evidence_contradiction"].mean(skipna=True),
            "contradiction_coverage": df["evidence_contradiction"].notna().mean(),
            "evidence_timeliness_num_mean": df["evidence_timeliness_num"].mean(skipna=True),
            "evidence_gaps_num_mean": df["evidence_gaps_num"].mean(skipna=True),
            "S_int_evidence_mean": df["S_int_evidence"].mean(skipna=True),
        })
    return pd.DataFrame(rows)


def failure_profile() -> pd.DataFrame:
    rows = []
    for ds, name in FULL:
        df = _merged(ds)
        row = {"dataset": name, "n": len(df)}
        for f in FAILURES:
            row[f] = pd.to_numeric(df[f], errors="coerce").mean(skipna=True)
        any_fail = (df[FAILURES].apply(pd.to_numeric, errors="coerce").fillna(0).sum(axis=1) > 0)
        row["any_output_failure"] = any_fail.mean()
        rows.append(row)
    return pd.DataFrame(rows)


def accuracy_profile() -> pd.DataFrame:
    """Overall + low/high claim-stratum accuracy from accuracy_by_claim_stratum.csv."""
    rows = []
    for ds, name in FULL:
        acc = pd.read_csv(RES / ds / "accuracy_by_claim_stratum.csv").set_index("stratum")
        def g(stratum, col):
            return acc.loc[stratum, col] if stratum in acc.index else float("nan")
        rows.append({
            "dataset": name,
            "n_sup_ref_full": g("full", "n_sup_ref"),
            "binary_acc_full": g("full", "binary_acc_supref"),
            "three_way_acc_full": g("full", "three_way_acc"),
            "abstention_full": g("full", "abstention_rate"),
            "binary_acc_lowamb": g("low", "binary_acc_supref"),
            "binary_acc_highamb": g("high", "binary_acc_supref"),
        })
    return pd.DataFrame(rows)


def label_assoc_profile() -> pd.DataFrame:
    rows = []
    corrected_rows = []
    for ds, name in FULL:
        p = RES / ds / "ambiguity_label_association.csv"
        if p.exists():
            a = pd.read_csv(p)
            for _, r in a.iterrows():
                rows.append({"dataset": name, "axis": r["axis"], "chi2": r["chi2"],
                             "cramers_v": r["cramers_v"], "n": r["n"]})
        corrected_path = RES / ds / "ambiguity_label_association_corrected.csv"
        if corrected_path.exists():
            corrected = pd.read_csv(corrected_path)
            for _, r in corrected.iterrows():
                rec = {"dataset": name}
                rec.update(r.to_dict())
                corrected_rows.append(rec)
    if corrected_rows:
        pd.DataFrame(corrected_rows).to_csv(OUT / "label_association_corrected.csv", index=False)
    return pd.DataFrame(rows)


def main() -> None:
    tables = {
        "claim_profile": claim_profile(),
        "evidence_profile": evidence_profile(),
        "failure_profile": failure_profile(),
        "accuracy_profile": accuracy_profile(),
        "label_association": label_assoc_profile(),
    }
    for name, df in tables.items():
        df.to_csv(OUT / f"{name}.csv", index=False)
        print(f"\n===== {name} =====")
        print(df.round(4).to_string(index=False))
    corrected_path = OUT / "label_association_corrected.csv"
    if corrected_path.exists():
        corrected = pd.read_csv(corrected_path)
        print("\n===== label_association_corrected =====")
        print(corrected.round(4).to_string(index=False))
    print(f"\nWrote cross-dataset tables to {OUT}")


if __name__ == "__main__":
    main()
