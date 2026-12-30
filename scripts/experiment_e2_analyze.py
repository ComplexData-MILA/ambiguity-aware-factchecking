#!/usr/bin/env python3
"""
Experiment E2 (FAccT 2027 revision), step 2: analyse the blind human ratings.

Inputs
------
human_validation/e2/key_hidden.csv              written by experiment_e2_make_sample.py
human_validation/e2/ratings/<rater>.xlsx|csv    one file per rater, the filled annotation sheet
                                                (columns item_id and the three Q columns with 0/1)

For each flag (Q1 -> evidence_reasoning_failure, Q2 -> internal_contradiction,
Q3 -> temporal_reasoning_failure) and for each dataset and pooled:
  * inter-rater agreement (Cohen's kappa, mean over rater pairs)
  * human label: strict (all raters say 1), lenient (any rater says 1), majority (if >= 3 raters)
  * precision  = P(human = 1 | judge flag = 1)   with Wilson 95% CI
  * miss rate  = P(human = 1 | judge flag = 0)   with Wilson 95% CI
  * judge-vs-human Cohen's kappa
  * estimated true failure rate among correct verdicts
        rate = P(flag=1) * precision + (1 - P(flag=1)) * miss
    where P(flag=1) is the flag rate in the full population of correct verdicts
    (population_flag_rates.csv); 95% CI by stratified bootstrap (resampling inside the flagged and
    unflagged strata of each dataset).
  * secondary: precision and miss rate by evidence condition (all_support / mixed / all_refute).

Outputs: human_validation/e2/e2_results.csv, e2_results_by_evidence_group.csv, e2_results.md
Run:     python scripts/experiment_e2_analyze.py [--rule strict|lenient|majority] [--boot 2000]
"""
from __future__ import annotations

import argparse
import itertools
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

REPO = Path(__file__).resolve().parents[1]
E2 = REPO / "human_validation" / "e2"
RATINGS = E2 / "ratings"
QCOLS = {"Q1": "evidence_reasoning_failure", "Q2": "internal_contradiction", "Q3": "temporal_reasoning_failure"}
PRETTY = {"evidence_reasoning_failure": "Evidence-reasoning failure", "internal_contradiction": "Internal contradiction",
          "temporal_reasoning_failure": "Temporal-reasoning failure"}
Z = norm.ppf(0.975)


def wilson(k: int, n: int) -> tuple[float, float, float]:
    if n == 0:
        return float("nan"), float("nan"), float("nan")
    p = k / n
    denom = 1 + Z * Z / n
    centre = (p + Z * Z / (2 * n)) / denom
    half = Z * math.sqrt(p * (1 - p) / n + Z * Z / (4 * n * n)) / denom
    return p, centre - half, centre + half


def cohen_kappa(a: np.ndarray, b: np.ndarray) -> float:
    n = len(a)
    if n == 0:
        return float("nan")
    po = (a == b).mean()
    pe = (a.mean() * b.mean()) + ((1 - a.mean()) * (1 - b.mean()))
    return float("nan") if pe == 1 else (po - pe) / (1 - pe)


def load_ratings() -> dict[str, pd.DataFrame]:
    files = sorted(list(RATINGS.glob("*.xlsx")) + list(RATINGS.glob("*.csv")))
    if not files:
        raise SystemExit(f"No rating files found in {RATINGS}. Put one filled sheet per rater there.")
    out = {}
    for f in files:
        df = pd.read_excel(f) if f.suffix == ".xlsx" else pd.read_csv(f)
        cols = {c: q for q in QCOLS for c in df.columns if str(c).startswith(q)}
        df = df.rename(columns=cols)[["item_id"] + list(QCOLS)].copy()
        for q in QCOLS:
            df[q] = pd.to_numeric(df[q], errors="coerce")
        out[f.stem] = df.set_index("item_id")
    return out


def human_label(ratings: dict[str, pd.DataFrame], q: str, rule: str) -> pd.Series:
    mat = pd.concat([r[q].rename(name) for name, r in ratings.items()], axis=1).dropna()
    if rule == "strict":
        return (mat.min(axis=1) == 1).astype(int)
    if rule == "lenient":
        return (mat.max(axis=1) == 1).astype(int)
    return (mat.mean(axis=1) > 0.5).astype(int)  # majority (ties -> 0)


def inter_rater_kappa(ratings: dict[str, pd.DataFrame], q: str) -> float:
    names = list(ratings)
    if len(names) < 2:
        return float("nan")
    ks = []
    for a, b in itertools.combinations(names, 2):
        m = pd.concat([ratings[a][q], ratings[b][q]], axis=1).dropna()
        ks.append(cohen_kappa(m.iloc[:, 0].to_numpy(), m.iloc[:, 1].to_numpy()))
    return float(np.nanmean(ks))


def estimate(key: pd.DataFrame, human: pd.Series, flag: str, p_flag: float, rng: np.random.Generator, boot: int) -> dict:
    # the "ic_extra" stratum was selected on the internal-contradiction flag: it is used for that
    # flag only; evidence-reasoning and temporal estimates use the two ER-stratified cells.
    if flag != "internal_contradiction" and "stratum" in key:
        key = key[key["stratum"].isin(["flagged", "unflagged"])]
    d = key.join(human.rename("human"), how="inner")
    fl, un = d[d[flag] == 1], d[d[flag] == 0]
    prec, pl, ph = wilson(int(fl["human"].sum()), len(fl))
    miss, ml, mh = wilson(int(un["human"].sum()), len(un))
    rate = p_flag * prec + (1 - p_flag) * miss
    # stratified bootstrap
    bs = []
    for _ in range(boot):
        pr = fl["human"].sample(frac=1, replace=True, random_state=int(rng.integers(1e9))).mean() if len(fl) else np.nan
        mi = un["human"].sample(frac=1, replace=True, random_state=int(rng.integers(1e9))).mean() if len(un) else np.nan
        bs.append(p_flag * pr + (1 - p_flag) * mi)
    lo, hi = np.nanpercentile(bs, [2.5, 97.5])
    kj = cohen_kappa(d[flag].to_numpy(), d["human"].to_numpy())
    return {"n_flagged": len(fl), "n_unflagged": len(un), "precision": prec, "precision_ci_low": pl, "precision_ci_high": ph,
            "miss_rate": miss, "miss_ci_low": ml, "miss_ci_high": mh, "judge_flag_rate_population": p_flag,
            "estimated_true_rate": rate, "true_rate_ci_low": lo, "true_rate_ci_high": hi, "judge_vs_human_kappa": kj}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--rule", default="strict", choices=["strict", "lenient", "majority"])
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--exclude-pilot", action="store_true", help="drop pilot items from the analysis")
    args = ap.parse_args()
    rng = np.random.default_rng(0)

    key = pd.read_csv(E2 / "key_hidden.csv").set_index("item_id")
    if args.exclude_pilot:
        key = key[key["pilot"] == 0]
    pop = pd.read_csv(E2 / "population_flag_rates.csv").set_index("dataset")
    ratings = load_ratings()
    print(f"raters: {list(ratings)}; items in key: {len(key)}; rule: {args.rule}")

    rows, rows_ev = [], []
    for q, flag in QCOLS.items():
        human = human_label(ratings, q, args.rule)
        kappa_rr = inter_rater_kappa(ratings, q)
        for ds in list(pop.index) + ["pooled"]:
            k = key if ds == "pooled" else key[key["dataset"] == ds]
            if ds == "pooled":  # population flag rate weighted by population size
                w = pop["n_correct_with_output"]; p_flag = float((pop[f"p_{flag}"] * w).sum() / w.sum())
            else:
                p_flag = float(pop.loc[ds, f"p_{flag}"])
            est = estimate(k, human, flag, p_flag, rng, args.boot)
            rows.append({"flag": PRETTY[flag], "dataset": ds, "rule": args.rule, "inter_rater_kappa": kappa_rr, **est})
        for grp in ["all_support", "mixed", "all_refute"]:
            k = key[key["evidence_group"] == grp]
            if len(k) == 0:
                continue
            d = k.join(human.rename("human"), how="inner")
            fl, un = d[d[flag] == 1], d[d[flag] == 0]
            rows_ev.append({"flag": PRETTY[flag], "evidence_group": grp, "n_flagged": len(fl), "n_unflagged": len(un),
                            "precision": fl["human"].mean() if len(fl) else np.nan, "miss_rate": un["human"].mean() if len(un) else np.nan})

    res = pd.DataFrame(rows); res_ev = pd.DataFrame(rows_ev)
    res.to_csv(E2 / "e2_results.csv", index=False); res_ev.to_csv(E2 / "e2_results_by_evidence_group.csv", index=False)

    pd.set_option("display.width", 220)
    show = res.copy()
    for c in ["precision", "precision_ci_low", "precision_ci_high", "miss_rate", "miss_ci_low", "miss_ci_high",
              "judge_flag_rate_population", "estimated_true_rate", "true_rate_ci_low", "true_rate_ci_high"]:
        show[c] = (100 * show[c]).round(1)
    show["inter_rater_kappa"] = show["inter_rater_kappa"].round(2); show["judge_vs_human_kappa"] = show["judge_vs_human_kappa"].round(2)
    print(show.to_string(index=False))
    print("\n-- by evidence condition"); print(res_ev.round(3).to_string(index=False))

    md = [f"# E2 results (rule = {args.rule}, raters = {', '.join(ratings)})\n",
          "precision = share of judge-flagged outputs where humans also find the failure; miss rate = share of unflagged outputs where humans find it; "
          "estimated true rate = P(flag)·precision + (1−P(flag))·miss, with stratified-bootstrap 95% CI.\n",
          show[["flag", "dataset", "n_flagged", "n_unflagged", "inter_rater_kappa", "precision", "precision_ci_low", "precision_ci_high",
                "miss_rate", "miss_ci_low", "miss_ci_high", "judge_flag_rate_population", "estimated_true_rate", "true_rate_ci_low", "true_rate_ci_high",
                "judge_vs_human_kappa"]].to_markdown(index=False),
          "\n## By evidence condition\n", res_ev.round(3).to_markdown(index=False)]
    (E2 / "e2_results.md").write_text("\n".join(md))
    print(f"\nWrote {E2}/e2_results.csv, e2_results_by_evidence_group.csv, e2_results.md")


if __name__ == "__main__":
    main()
