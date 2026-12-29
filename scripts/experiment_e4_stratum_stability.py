#!/usr/bin/env python3
"""
Experiment E4 (FAccT 2027 revision): are the low / mid / high claim-ambiguity strata stable?

Reviewer ZSvM / AC point 4: the paper conditions on claim-ambiguity strata because exact scores
are noisy, but never shows how often a claim keeps its stratum when the judge or the prompt
changes. This script uses data that already exists in the repo (no LLM calls):

  (a) Construct-level study: 100 LiveFact claims scored by 3 judges x 3 framings of "claim
      ambiguity" (data/experiments/judge_agreement/raw_judgments.jsonl). Each (judge, framing)
      is one rater. Pairs are split into: same judge / different framing, same framing /
      different judge, and all pairs.
  (b) Paraphrase study: for each of 4 settings (llama3.1:8b or gemma2:9b x COVIDFact or FEVER),
      the three LLM-judged claim dimensions (temporal, geographic, lexical polysemy) were scored
      under paraphrased prompts (data/prompt_sensitivity/claim/*.csv, variants 1 and 2 are
      available for every dimension). S_c^(v) = mean(polysemy_v, vagueness, temporal_v, geo_v),
      with the lexicon-based vagueness score taken from results/<dataset>/merged_per_claim.csv
      (it does not depend on a prompt). Raters = paraphrase variants.

For every rater, strata are dataset-internal tertiles computed with the same rule as the audit
(analyze_ambiguity_with_evidence.tertile_label: x <= q33 -> low, x >= q66 -> high, else mid).
For every pair of raters: % of claims in the same stratum, % that moved one step, % that moved
low <-> high, and quadratic-weighted Cohen's kappa on the stratum labels.

Writes results/judge_agreement/e4_*.csv and results/cross_dataset/e4_summary.{md,tex}
Run:   python scripts/experiment_e4_stratum_stability.py
"""
from __future__ import annotations

import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
RES = REPO / "results"
OUT_JA = RES / "judge_agreement"
OUT_X = RES / "cross_dataset"
OUT_JA.mkdir(parents=True, exist_ok=True)
OUT_X.mkdir(parents=True, exist_ok=True)

RAW = REPO / "data/experiments/judge_agreement/raw_judgments.jsonl"
PS = REPO / "data/prompt_sensitivity/claim"
JUDGES = ["llama3.1:8b", "qwen2.5:7b-instruct", "gpt-4o-mini"]  # the three judges used in the paper
LEVELS = ["low", "mid", "high"]
LEVEL_IDX = {l: i for i, l in enumerate(LEVELS)}

# paraphrase files: setting -> (dataset results dir, file suffix)
SETTINGS = {
    "llama3.1:8b / COVIDFact": ("covidfact", ""),
    "llama3.1:8b / FEVER": ("fever_4000", "_fever"),
    "gemma2:9b / COVIDFact": ("covidfact", "_gemma_covid"),
    "gemma2:9b / FEVER": ("fever_4000", "_gemma_fever"),
}
DIMS = {  # metric file stem -> score column
    "temporal_underspecification": "temporal_underspecification",
    "geographic_underspecification": "geographic_underspecification",
    "lexical_polysemy": "claim_level_score_approx",
}


# ---------- strata and agreement ---------- #

def tertile_label(s: pd.Series) -> pd.Series:
    """Same rule as the audit script. Cutoffs come from np.quantile and are rounded to 9 decimals,
    because pandas' Series.quantile can return e.g. 0.29999999999999927 for an observed value of 0.3
    (pandas 2.3.x), which would push every claim scored exactly 0.3 into the wrong stratum."""
    s = s.astype(float).round(9)  # round scores and cutoffs the same way, so ties at a cutoff are classified consistently
    valid = s.dropna().to_numpy(dtype=float)
    q33, q66 = (round(float(q), 9) for q in np.quantile(valid, [1 / 3, 2 / 3]))

    def lab(x: float) -> str:
        if pd.isna(x):
            return "unknown"
        if x <= q33:
            return "low"
        if x >= q66:
            return "high"
        return "mid"

    return s.apply(lab)


def weighted_kappa(a: list[str], b: list[str]) -> float:
    """Quadratic-weighted Cohen's kappa on ordinal labels low < mid < high."""
    k = len(LEVELS)
    o = np.zeros((k, k))
    for x, y in zip(a, b):
        o[LEVEL_IDX[x], LEVEL_IDX[y]] += 1
    n = o.sum()
    if n == 0:
        return float("nan")
    w = np.array([[(i - j) ** 2 / (k - 1) ** 2 for j in range(k)] for i in range(k)])
    e = np.outer(o.sum(1), o.sum(0)) / n
    denom = (w * e).sum()
    return float("nan") if denom == 0 else 1 - (w * o).sum() / denom


def pair_stats(a: pd.Series, b: pd.Series) -> dict[str, float]:
    m = pd.DataFrame({"a": a, "b": b}).dropna()
    m = m[(m.a != "unknown") & (m.b != "unknown")]
    ia = m.a.map(LEVEL_IDX).to_numpy(); ib = m.b.map(LEVEL_IDX).to_numpy()
    d = np.abs(ia - ib)
    return {"n": int(len(m)), "pct_same": 100 * (d == 0).mean(), "pct_one_step": 100 * (d == 1).mean(),
            "pct_low_high": 100 * (d == 2).mean(), "weighted_kappa": weighted_kappa(m.a.tolist(), m.b.tolist())}


def group_sizes(lab: pd.Series) -> str:
    c = lab.value_counts()
    return "/".join(str(int(c.get(l, 0))) for l in LEVELS)


# ---------- (a) construct-level study ---------- #

def construct_study() -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = [json.loads(l) for l in RAW.open()]
    df = pd.DataFrame([r for r in rows if r["task"] == "claim_ambiguity" and r["judge"] in JUDGES and r.get("error") is None])
    wide = df.pivot_table(index="claim_id", columns=["judge", "prompt_variant"], values="ambiguity_score", aggfunc="first")
    raters = list(wide.columns)
    strata = pd.DataFrame({r: tertile_label(wide[r]) for r in raters}, index=wide.index)
    sizes = pd.DataFrame([{"judge": j, "framing": f, "n_claims": int(wide[(j, f)].notna().sum()),
                           "low/mid/high": group_sizes(strata[(j, f)]),
                           "q33": wide[(j, f)].quantile(1 / 3), "q66": wide[(j, f)].quantile(2 / 3)} for j, f in raters])
    pairs = []
    for (j1, f1), (j2, f2) in itertools.combinations(raters, 2):
        kind = "same judge, different framing" if j1 == j2 else ("same framing, different judge" if f1 == f2 else "different judge and framing")
        pairs.append({"rater_a": f"{j1} | {f1}", "rater_b": f"{j2} | {f2}", "pair_type": kind, **pair_stats(strata[(j1, f1)], strata[(j2, f2)])})
    return pd.DataFrame(pairs), sizes


# ---------- (b) paraphrase study ---------- #

def paraphrase_study() -> tuple[pd.DataFrame, pd.DataFrame]:
    pairs, sizes = [], []
    for setting, (ds_dir, suffix) in SETTINGS.items():
        merged = pd.read_csv(RES / ds_dir / "merged_per_claim.csv")[["claim", "vagueness"]].drop_duplicates("claim")
        per_dim: dict[str, pd.DataFrame] = {}
        for stem, col in DIMS.items():
            p = PS / f"{stem}{suffix}.csv"
            d = pd.read_csv(p)
            d = d[d["error"].isna()] if "error" in d else d
            per_dim[stem] = d.pivot_table(index=["claim_id", "claim"], columns="variant", values=col, aggfunc="first")
        variants = sorted(set.intersection(*(set(v.columns) for v in per_dim.values())))
        idx = per_dim["temporal_underspecification"].index
        for stem in per_dim:
            idx = idx.intersection(per_dim[stem].index)
        claims = pd.DataFrame(index=idx).reset_index()
        claims = claims.merge(merged, on="claim", how="left")
        sc = {}
        for v in variants:
            parts = [per_dim[stem].loc[idx, v].to_numpy() for stem in DIMS] + [claims["vagueness"].to_numpy()]
            sc[v] = pd.Series(np.nanmean(np.vstack(parts), axis=0), index=idx)
        strata = {v: tertile_label(sc[v]) for v in variants}
        for v in variants:
            sizes.append({"setting": setting, "variant": v, "n_claims": int(sc[v].notna().sum()), "low/mid/high": group_sizes(strata[v]),
                          "n_missing_vagueness": int(claims["vagueness"].isna().sum())})
        for v1, v2 in itertools.combinations(variants, 2):
            pairs.append({"setting": setting, "rater_a": f"S_c variant {v1}", "rater_b": f"S_c variant {v2}", "pair_type": "paraphrase (same definition)",
                          **pair_stats(strata[v1], strata[v2])})
            # per-dimension stability, for the supplement
            for stem in DIMS:
                a = tertile_label(per_dim[stem].loc[idx, v1]); b = tertile_label(per_dim[stem].loc[idx, v2])
                pairs.append({"setting": setting, "rater_a": f"{stem} variant {v1}", "rater_b": f"{stem} variant {v2}",
                              "pair_type": f"paraphrase, {stem} only", **pair_stats(a, b)})
    return pd.DataFrame(pairs), pd.DataFrame(sizes)


def summarize(df: pd.DataFrame, by: str) -> pd.DataFrame:
    g = df.groupby(by)
    out = g[["pct_same", "pct_one_step", "pct_low_high", "weighted_kappa"]].mean()
    out["n_pairs"] = g.size()
    out["kappa_min"] = g["weighted_kappa"].min(); out["kappa_max"] = g["weighted_kappa"].max()
    return out


def main() -> None:
    c_pairs, c_sizes = construct_study()
    p_pairs, p_sizes = paraphrase_study()
    c_pairs.to_csv(OUT_JA / "e4_construct_pairs.csv", index=False)
    c_sizes.to_csv(OUT_JA / "e4_construct_rater_sizes.csv", index=False)
    p_pairs.to_csv(OUT_JA / "e4_paraphrase_pairs.csv", index=False)
    p_sizes.to_csv(OUT_JA / "e4_paraphrase_rater_sizes.csv", index=False)

    c_sum = summarize(c_pairs, "pair_type")
    p_main = p_pairs[p_pairs["pair_type"] == "paraphrase (same definition)"]
    p_sum = summarize(p_main, "setting")
    rows = [{"comparison": "Paraphrase of the same definition ($S_c$, 4 settings)", **p_main[["pct_same", "pct_one_step", "pct_low_high", "weighted_kappa"]].mean().to_dict(),
             "n_pairs": len(p_main), "kappa_min": p_main.weighted_kappa.min(), "kappa_max": p_main.weighted_kappa.max()}]
    for kind in ["same judge, different framing", "same framing, different judge", "different judge and framing"]:
        r = c_sum.loc[kind]
        rows.append({"comparison": kind[0].upper() + kind[1:] + " (LiveFact, 100 claims)", **r.to_dict()})
    summary = pd.DataFrame(rows)
    summary.to_csv(OUT_X / "e4_summary.csv", index=False)

    pd.set_option("display.width", 200)
    print("===== (a) construct-level study: rater group sizes (low/mid/high) ====="); print(c_sizes.round(3).to_string(index=False))
    print("\n===== (a) pairwise stability by pair type ====="); print(c_sum.round(3).to_string())
    print("\n===== (b) paraphrase study: S_c stability per setting ====="); print(p_sum.round(3).to_string())
    print("\n-- per-dimension paraphrase stability"); print(summarize(p_pairs[p_pairs["pair_type"] != "paraphrase (same definition)"], "pair_type").round(3).to_string())
    print("\n-- paraphrase rater group sizes"); print(p_sizes.to_string(index=False))
    print("\n===== PAPER TABLE ====="); print(summary.round(3).to_string(index=False))

    md = ["# Experiment E4: stability of the low / mid / high claim-ambiguity strata\n",
          "Strata are tertiles of each rater's own scores (same rule as the audit). Pair statistics: % of claims in the same stratum, "
          "% moved one step, % moved low <-> high, quadratic-weighted Cohen's kappa; averaged over rater pairs.\n",
          "## Summary\n", summary.round(3).to_markdown(index=False), "\n## Paraphrase study, per setting\n", p_sum.round(3).to_markdown(),
          "\n## Per-dimension paraphrase stability\n", summarize(p_pairs[p_pairs["pair_type"] != "paraphrase (same definition)"], "pair_type").round(3).to_markdown(),
          "\n## Construct-level study: rater group sizes\n", c_sizes.round(3).to_markdown(index=False),
          "\n## Paraphrase study: rater group sizes\n", p_sizes.to_markdown(index=False)]
    (OUT_X / "e4_summary.md").write_text("\n".join(md))

    tex = ["% Experiment E4 table. Generated by scripts/experiment_e4_stratum_stability.py",
           "\\begin{table}[t]\n\\centering\\small\n\\caption{Stability of the low/mid/high claim-ambiguity strata when the prompt or the judge changes. "
           "Strata are tertiles of each rater's own scores; cells are means over rater pairs. Paraphrase: the same definition of claim ambiguity "
           "reworded (the two prompt variants available for all three claim-side judges), $S_c$ recomputed from the paraphrased judges, four judge$\\times$dataset settings, "
           "100 claims each. Framing/judge: the 100-claim LiveFact sample scored by three judges under three definitions of claim ambiguity. "
           "$\\kappa_w$: quadratic-weighted Cohen's kappa.}\n\\label{tab:e4-stability}\n\\begin{tabular}{lrrrrr}\n\\toprule\n"
           "Comparison & Same stratum & One step & Low$\\leftrightarrow$high & $\\kappa_w$ & Pairs \\\\\n\\midrule"]
    for _, r in summary.iterrows():
        tex.append(f"{r['comparison']} & {r['pct_same']:.0f}\\% & {r['pct_one_step']:.0f}\\% & {r['pct_low_high']:.0f}\\% & {r['weighted_kappa']:.2f} & {int(r['n_pairs'])} \\\\")
    tex.append("\\bottomrule\n\\end{tabular}\n\\end{table}")
    (OUT_X / "e4_summary.tex").write_text("\n".join(tex))
    print(f"\nWrote {OUT_JA}/e4_*.csv and {OUT_X}/e4_summary.{{csv,md,tex}}")


if __name__ == "__main__":
    main()
