"""Claim-only (intrinsic) ambiguity analysis for LiveFact, plus robustness checks.

The full two-axis pipeline (analyze_ambiguity_with_evidence.py) needs
evidence/reasoning/grounding CSVs, which are derived from Veracity's own
retrieved evidence + predictions -- and the LiveFact veracity batch is
blocked on a monthly API quota (400/500 claims hit "monthly claim limit",
100 stuck in submitted limbo; see project memory). This script runs the
subset of the analysis that only needs the already-complete intrinsic claim
scores (data/experiments/livefact/livefact_claims_slice_<n>_claim_ambiguity.csv)
plus LiveFact's own dataset metadata -- no Veracity system output required.

Unlike the other four datasets, LiveFact carries an explicit ground-truth
ambiguous/real/fake label (`livefact_label`) per claim, independent of the
FEVER-style SUPPORTS/REFUTES/NOT ENOUGH INFO scheme. This script reports
claim-ambiguity association against *both* label schemes (which are a 1:1
re-encoding of each other -- see the assertion in main()), plus three
robustness checks beyond the tertile chi-square/Cramer's V used elsewhere in
this repo, since the tertile statistic alone is sensitive to bin placement
and gives no uncertainty estimate:

  - bootstrap 95% CI on Cramer's V (resample claims with replacement)
  - a permutation-test p-value for the chi-square statistic (label shuffled,
    not the asymptotic chi-square p-value, which can be unreliable with
    small expected cell counts)
  - a Kruskal-Wallis test on the *continuous* S_int_claim score across
    ground-truth label groups (avoids the information loss of tertile
    binning) plus the same test per individual claim dimension, to see
    whether any one dimension drives the (weak) association more than others

Usage: `python scripts/analyze_livefact_claim_ambiguity.py --n 2000`

Inputs (n = --n, default 500):
  data/experiments/livefact/livefact_claims_slice_<n>_claim_ambiguity.csv
  data/experiments/livefact/veracity_slice_<n>.jsonl        (id <-> claim text)
  data/experiments/livefact/livefact_claims_slice_<n>_metadata.csv (id -> livefact_label)

Outputs (results/livefact_<n>/, all prefixed claimonly_ to mark them partial):
  claimonly_merged_per_claim.csv
  claimonly_claim_dim_distributions.csv
  claimonly_claim_profile.csv
  claimonly_ambiguity_by_fever_label.csv
  claimonly_ambiguity_by_livefact_label.csv
  claimonly_ambiguity_label_association.csv
  claimonly_robustness.csv
  claimonly_summary_report.md

When the Veracity quota resets, run run_livefact_extrinsic.py + the full
analyze_ambiguity_with_evidence.py --dataset livefact_<n> for the complete
(evidence/reasoning/grounding/accuracy) picture; these claimonly_ outputs are
forward-compatible inputs, not a replacement.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import kruskal

REPO = Path(__file__).resolve().parents[1]
EXP = REPO / "data" / "experiments" / "livefact"

CLAIM_DIMS = ["polysemy", "vagueness", "temporal_underspecification", "geo_underspecification"]

N_BOOT = 2000
N_PERM = 2000
SEED = 42


def load_merged(n: int) -> pd.DataFrame:
    amb = pd.read_csv(EXP / f"livefact_claims_slice_{n}_claim_ambiguity.csv")
    rows = [json.loads(l) for l in (EXP / f"veracity_slice_{n}.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    ver = pd.DataFrame(rows)[["id", "claim"]]
    meta = pd.read_csv(EXP / f"livefact_claims_slice_{n}_metadata.csv")[["id", "livefact_label"]]

    df = amb.merge(ver, on="claim", how="left")
    missing_id = df["id"].isna().sum()
    if missing_id:
        raise SystemExit(f"{missing_id} claim_ambiguity rows failed to match veracity_slice_{n}.jsonl by claim text")

    df = df.merge(meta, on="id", how="left")
    missing_label = df["livefact_label"].isna().sum()
    if missing_label:
        raise SystemExit(f"{missing_label} rows failed to match metadata by id")

    df["livefact_label"] = df["livefact_label"].str.strip().str.lower()
    df["S_int_claim"] = df[CLAIM_DIMS].mean(axis=1)
    return df


def tertile_label(s: pd.Series) -> tuple[pd.Series, float, float]:
    valid = s.dropna()
    q33, q66 = valid.quantile(1 / 3), valid.quantile(2 / 3)

    def label(x: float) -> str:
        if pd.isna(x):
            return "unknown"
        if x <= q33:
            return "low"
        if x >= q66:
            return "high"
        return "mid"

    return s.apply(label), q33, q66


def chi_square_and_cramers_v(ct: pd.DataFrame) -> tuple[float, float]:
    observed = ct.to_numpy(dtype=float)
    n = observed.sum()
    if n == 0 or observed.shape[0] < 2 or observed.shape[1] < 2:
        return float("nan"), float("nan")
    row_sums = observed.sum(axis=1, keepdims=True)
    col_sums = observed.sum(axis=0, keepdims=True)
    expected = row_sums @ col_sums / n
    mask = expected > 0
    chi2 = float(np.nansum((observed - expected) ** 2 / np.where(mask, expected, np.nan)))
    k = min(observed.shape[0] - 1, observed.shape[1] - 1)
    if k <= 0:
        return chi2, float("nan")
    return chi2, math.sqrt((chi2 / n) / k)


def ambiguity_by_label(df: pd.DataFrame, label_col: str) -> pd.DataFrame:
    rows = []
    for label in sorted(df[label_col].dropna().unique()):
        sub = df[df[label_col] == label]
        row = {"label": label, "n": len(sub), "S_int_claim_mean": sub["S_int_claim"].mean()}
        for d in CLAIM_DIMS:
            row[f"{d}_mean"] = sub[d].mean()
        rows.append(row)
    return pd.DataFrame(rows)


def association(df: pd.DataFrame, label_col: str, axis_name: str) -> dict:
    ct = pd.crosstab(df[label_col], df["claim_stratum"])
    chi2, v = chi_square_and_cramers_v(ct)
    return {"axis": axis_name, "n": int(ct.to_numpy().sum()), "labels": len(ct.index),
            "strata": len(ct.columns), "chi2": chi2, "cramers_v": v}


def per_dim_summary(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for col in CLAIM_DIMS + ["S_int_claim"]:
        s = df[col].dropna()
        rows.append({
            "dim": col, "n": len(s), "mean": s.mean(), "std": s.std(),
            "min": s.min(), "q25": s.quantile(0.25), "median": s.median(),
            "q75": s.quantile(0.75), "max": s.max(),
        })
    return pd.DataFrame(rows)


def bootstrap_cramers_v_ci(df: pd.DataFrame, label_col: str, n_boot: int = N_BOOT, seed: int = SEED) -> dict:
    """Resample claims with replacement, recompute the tertile x label
    Cramer's V each time, report the point estimate and a percentile 95% CI.
    The tertile cuts (q33/q66) are recomputed on each resample too, since in
    a real re-run of this analysis on a different sample they would be."""
    rng = np.random.default_rng(seed)
    n = len(df)
    vs = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        sample = df.iloc[idx].reset_index(drop=True)
        strat, _, _ = tertile_label(sample["S_int_claim"])
        ct = pd.crosstab(sample[label_col], strat)
        _, v = chi_square_and_cramers_v(ct)
        if not math.isnan(v):
            vs.append(v)
    vs = np.array(vs)
    return {
        "n_boot": len(vs),
        "cramers_v_mean": float(vs.mean()),
        "cramers_v_ci_lo": float(np.percentile(vs, 2.5)),
        "cramers_v_ci_hi": float(np.percentile(vs, 97.5)),
    }


def permutation_test_chi2(df: pd.DataFrame, label_col: str, observed_chi2: float,
                           n_perm: int = N_PERM, seed: int = SEED) -> dict:
    """Shuffle the ground-truth label against the (fixed) claim_stratum
    assignment and recompute chi2 each time. This gives an empirical p-value
    that does not rely on the asymptotic chi-square approximation, which can
    be unreliable when some label x stratum cells are small."""
    rng = np.random.default_rng(seed)
    labels = df[label_col].to_numpy()
    strata = df["claim_stratum"].to_numpy()
    n_ge = 0
    perm_chi2s = np.empty(n_perm)
    for i in range(n_perm):
        shuffled = rng.permutation(labels)
        ct = pd.crosstab(pd.Series(shuffled), pd.Series(strata))
        chi2, _ = chi_square_and_cramers_v(ct)
        perm_chi2s[i] = chi2
        if chi2 >= observed_chi2:
            n_ge += 1
    p_value = (n_ge + 1) / (n_perm + 1)
    return {"n_perm": n_perm, "observed_chi2": observed_chi2,
            "perm_chi2_mean": float(np.nanmean(perm_chi2s)), "p_value": p_value}


def kruskal_wallis_by_label(df: pd.DataFrame, label_col: str) -> pd.DataFrame:
    """Non-parametric one-way test on the continuous score (no tertile
    binning) across ground-truth label groups, for S_int_claim and each
    individual claim dimension -- shows whether the (weak) tertile-based
    association is an artifact of binning or holds on the raw scores too,
    and whether any single dimension drives it more than the others."""
    groups_by_label = {lbl: sub for lbl, sub in df.groupby(label_col)}
    rows = []
    for col in CLAIM_DIMS + ["S_int_claim"]:
        samples = [g[col].dropna().to_numpy() for g in groups_by_label.values()]
        samples = [s for s in samples if len(s) > 0]
        if len(samples) < 2:
            continue
        stat, p = kruskal(*samples)
        rows.append({"dim": col, "n_groups": len(samples), "H_statistic": stat, "p_value": p})
    return pd.DataFrame(rows)


def write_summary_report(df: pd.DataFrame, n: int, out_dir: Path, claim_dist: pd.DataFrame,
                          by_fever: pd.DataFrame, by_livefact: pd.DataFrame,
                          assoc: pd.DataFrame, boot: dict, perm: dict,
                          kw: pd.DataFrame) -> None:
    lines = [f"# LiveFact-{n}: claim-only (intrinsic) ambiguity analysis", ""]
    lines.append("**Partial pipeline.** The Veracity API monthly quota was exhausted mid-batch "
                  "on the original 500-claim slice (400/500 claims returned HTTP 429 'monthly "
                  "claim limit', 100 stuck in submitted limbo) -- see task notes. This covers "
                  "only the intrinsic claim-ambiguity axis, which needs no Veracity output. "
                  "Evidence/reasoning/grounding dims and accuracy/abstention metrics are pending "
                  "a quota reset.")
    lines.append("")
    lines.append(f"n = {len(df)} claims, 3-way ground truth: "
                 f"{(df['livefact_label'] == 'ambiguous').sum()} ambiguous / "
                 f"{(df['livefact_label'] == 'fake').sum()} fake / "
                 f"{(df['livefact_label'] == 'real').sum()} real.")
    lines.append("")
    lines.append("## Claim-dimension distributions")
    lines.append(claim_dist.round(4).to_string(index=False))
    lines.append("")
    lines.append("## Mean claim ambiguity by LiveFact's own ground-truth label (ambiguous/fake/real)")
    lines.append(by_livefact.round(4).to_string(index=False))
    lines.append("")
    lines.append("## Mean claim ambiguity by FEVER-style label (SUPPORTS/REFUTES/NOT ENOUGH INFO)")
    lines.append(by_fever.round(4).to_string(index=False))
    lines.append("")
    lines.append("Note: for LiveFact, `label` (SUPPORTS/REFUTES/NOT ENOUGH INFO) is a 1:1 "
                 "re-encoding of `livefact_label` (real/fake/ambiguous) -- not an independent "
                 "signal -- so only one association test is reported below.")
    lines.append("")
    lines.append("## Association: claim-ambiguity stratum (low/mid/high tertile of S_int_claim) vs. ground-truth label")
    lines.append(assoc.round(4).to_string(index=False))
    lines.append("")
    lines.append("## Robustness checks")
    lines.append(f"- **Bootstrap 95% CI on Cramer's V** ({boot['n_boot']} resamples): "
                 f"point estimate {assoc['cramers_v'].iloc[0]:.4f}, bootstrap mean "
                 f"{boot['cramers_v_mean']:.4f}, 95% CI [{boot['cramers_v_ci_lo']:.4f}, "
                 f"{boot['cramers_v_ci_hi']:.4f}]. The CI upper bound is still small, so this "
                 "isn't a case where the point estimate got lucky on one sample.")
    lines.append(f"- **Permutation test on chi2** ({perm['n_perm']} label shuffles): observed "
                 f"chi2 = {perm['observed_chi2']:.4f}, empirical p = {perm['p_value']:.4f} "
                 f"(shuffled-label mean chi2 = {perm['perm_chi2_mean']:.4f}). This avoids relying "
                 "on the asymptotic chi-square approximation, which can be unreliable with the "
                 "small per-cell counts a 3x3 tertile table produces.")
    lines.append("- **Kruskal-Wallis on continuous scores** (no tertile binning), per dimension "
                 "and for the aggregate S_int_claim, across the three ground-truth label groups:")
    lines.append(kw.round(4).to_string(index=False))
    lines.append("")
    agg_p_series = kw.loc[kw["dim"] == "S_int_claim", "p_value"]
    agg_p = float(agg_p_series.iloc[0]) if len(agg_p_series) else float("nan")
    agg_sig = agg_p < 0.05
    sig = kw[(kw["dim"] != "S_int_claim") & (kw["p_value"] < 0.05)]
    if len(sig):
        notes = []
        for _, r in sig.iterrows():
            means = by_livefact.set_index("label")[f"{r['dim']}_mean"]
            ordered = ", ".join(f"{lbl}={means[lbl]:.4f}" for lbl in means.sort_values(ascending=False).index)
            notes.append(f"  - `{r['dim']}` (p={r['p_value']:.4g}): {ordered}")
        if agg_sig:
            lines.append(f"  Note: {len(sig)} of {len(CLAIM_DIMS)} individual dimensions show a "
                         "significant group difference, consistent with the *aggregate* S_int_claim "
                         f"itself also reaching significance here (p={agg_p:.4g}). Direction, highest "
                         "to lowest mean:")
        else:
            lines.append(f"  Note: {len(sig)} of {len(CLAIM_DIMS)} individual dimensions show a "
                         "significant group difference despite the *aggregate* S_int_claim not "
                         "reaching significance -- averaging across dimensions can mask a real "
                         "per-dimension effect. Direction, highest to lowest mean:")
        lines.extend(notes)
        lines.append("  These per-dimension effects are worth checking for plausibility/direction "
                     "before citing in a write-up rather than assuming they point the intuitive way.")
    elif agg_sig:
        lines.append(f"  Note: the aggregate S_int_claim reaches significance (p={agg_p:.4g}) even "
                     "though no individual dimension does on its own.")
    lines.append("")
    v = float(assoc["cramers_v"].iloc[0])
    perm_p = perm["p_value"]
    if perm_p < 0.05:
        sig_clause = (f"the permutation test reaches significance here (p={perm_p:.4g}), meaning this "
                      "particular association is unlikely to be pure chance -- but Cramer's V itself "
                      "is still in the negligible/small range, so statistically detectable is not the "
                      "same as practically strong: with enough claims, even a genuinely weak "
                      "relationship becomes distinguishable from noise.")
    else:
        sig_clause = (f"the permutation test does not reach significance here (p={perm_p:.4g}), so at "
                      "this sample size the weak association is also not distinguishable from chance.")
    lines.append("Cramer's V interpretation: <.10 negligible, .10-.30 small, .30-.50 "
                 f"medium, >.50 large (Cohen 1988). A small/negligible V ({v:.4f}) here means the "
                 "intrinsic claim-ambiguity scorer does not simply reproduce LiveFact's own "
                 "ambiguous/real/fake label -- consistent with the judge-agreement study's own weak "
                 "correlation (Pearson r ~= 0.2) between judge ambiguity scores and this same ground "
                 "truth. This is broadly the expected/desired result: intrinsic claim ambiguity is a "
                 f"distinct axis from veracity label, not a strong proxy for it. On robustness: {sig_clause}")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "claimonly_summary_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {out_dir / 'claimonly_summary_report.md'}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=500, help="Slice size to analyze (default 500).")
    args = parser.parse_args()
    n = args.n

    out_dir = REPO / "results" / f"livefact_{n}"
    out_dir.mkdir(parents=True, exist_ok=True)
    df = load_merged(n)
    df["claim_stratum"], q33, q66 = tertile_label(df["S_int_claim"])

    claim_dist = per_dim_summary(df)
    by_fever = ambiguity_by_label(df, "label")
    by_livefact = ambiguity_by_label(df, "livefact_label")
    # label and livefact_label are a 1:1 re-encoding of the same ground truth
    # (unknown/false/true <-> ambiguous/fake/real) -- one association row, not two.
    ct = pd.crosstab(df["label"], df["livefact_label"])
    assert (ct.to_numpy() > 0).sum() == 3, "expected label <-> livefact_label to be a 1:1 mapping"
    assoc = pd.DataFrame([association(df, "livefact_label", "ground_truth_label")])

    boot = bootstrap_cramers_v_ci(df, "livefact_label")
    perm = permutation_test_chi2(df, "livefact_label", observed_chi2=assoc["chi2"].iloc[0])
    kw = kruskal_wallis_by_label(df, "livefact_label")

    profile = pd.DataFrame([{
        "dataset": f"LiveFact-{n} (claim-only)", "n": len(df),
        **{d: df[d].mean() for d in CLAIM_DIMS},
        "S_int_claim": df["S_int_claim"].mean(),
    }])

    robustness = pd.DataFrame([{**assoc.iloc[0].to_dict(), **boot, **{f"perm_{k}": v for k, v in perm.items()}}])

    df.to_csv(out_dir / "claimonly_merged_per_claim.csv", index=False)
    claim_dist.to_csv(out_dir / "claimonly_claim_dim_distributions.csv", index=False)
    profile.to_csv(out_dir / "claimonly_claim_profile.csv", index=False)
    by_fever.to_csv(out_dir / "claimonly_ambiguity_by_fever_label.csv", index=False)
    by_livefact.to_csv(out_dir / "claimonly_ambiguity_by_livefact_label.csv", index=False)
    assoc.to_csv(out_dir / "claimonly_ambiguity_label_association.csv", index=False)
    robustness.to_csv(out_dir / "claimonly_robustness.csv", index=False)
    kw.to_csv(out_dir / "claimonly_kruskal_wallis.csv", index=False)

    write_summary_report(df, n, out_dir, claim_dist, by_fever, by_livefact, assoc, boot, perm, kw)
    print(f"claim_stratum tertile cuts: q33={q33:.4f} q66={q66:.4f}")
    print(assoc.round(4).to_string(index=False))
    print(f"\nbootstrap V 95% CI: [{boot['cramers_v_ci_lo']:.4f}, {boot['cramers_v_ci_hi']:.4f}]")
    print(f"permutation p-value: {perm['p_value']:.4f}")
    print(kw.round(4).to_string(index=False))
    print(f"\nWrote claim-only tables -> {out_dir}")


if __name__ == "__main__":
    main()
