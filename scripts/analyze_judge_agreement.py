#!/usr/bin/env python3
"""Analyze the judge-agreement study: inter-rater reliability across judge
models, prompt variants, and a human/proxy validation subset.

Directly answers reviewers tKGD/Tpmi: "Can the authors report agreement
across multiple judge models, prompt variants, and a small human validation
set?" / "Have you measured inter-rater reliability across judges or prompt
variants?"

Reads:
  data/experiments/judge_agreement/raw_judgments.jsonl
  data/experiments/judge_agreement/sample_100.csv
  data/experiments/judge_agreement/human_annotation_subset.csv  (rated_by column
      distinguishes claude_proxy rows from real human rows if both exist)

Writes to results/judge_agreement/:
  claim_ambiguity_agreement.csv        -- prompt-sensitivity / judge-sensitivity /
                                           full-cross Cohen's kappa + Fleiss' kappa
  claim_ambiguity_vs_ground_truth.csv  -- per-rater correlation with LiveFact's
                                           own ambiguous/not-ambiguous label
  claim_ambiguity_vs_human.csv         -- per-rater kappa vs human/proxy subset
  evidence_contradiction_agreement.csv
  evidence_contradiction_vs_human.csv
  summary_report.md                    -- narrative writeup, all numbers above,
                                           with an explicit [PROXY] caveat where
                                           the human arm is claude_proxy not real
                                           human annotation.

statsmodels is not installed in this environment, so Fleiss' kappa is
hand-implemented (standard formula, Fleiss 1971) rather than imported.
"""
from __future__ import annotations

import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from src.input_layer.evidence.evidence_contradiction import (  # noqa: E402
    _ambiguity_level_from_ec,
    compute_evidence_contradiction,
)

IN_DIR = REPO / "data" / "experiments" / "judge_agreement"
OUT_DIR = REPO / "results" / "judge_agreement"

JUDGES = ["llama3.1:8b", "qwen2.5:7b-instruct", "gpt-4o-mini"]
CLAIM_PROMPTS = ["v1_direct", "v2_interpretive_uncertainty", "v3_would_two_factcheckers_agree"]
EVIDENCE_PROMPTS = ["v1_pipeline_original", "v2_verifier_stance", "v3_courtroom_framing"]

LEVEL_CATS = ["low", "mid", "high"]
LABEL_CATS = ["SUPPORT", "CONTRADICT", "UNRELATED"]


def fleiss_kappa(table: np.ndarray) -> float:
    """Standard Fleiss (1971) kappa. table: N items x k categories, counts of
    raters assigning each category; every row must sum to the same n."""
    n_items, n_cats = table.shape
    n_raters = table.sum(axis=1)
    assert np.all(n_raters == n_raters[0]), "unequal raters per item"
    n = n_raters[0]
    p_j = table.sum(axis=0) / (n_items * n)
    P_i = (np.sum(table ** 2, axis=1) - n) / (n * (n - 1))
    P_bar = P_i.mean()
    P_e_bar = np.sum(p_j ** 2)
    if P_e_bar >= 1.0:
        return 1.0
    return (P_bar - P_e_bar) / (1 - P_e_bar)


def counts_table(pivot: pd.DataFrame, categories: list[str]) -> np.ndarray:
    cat_idx = {c: i for i, c in enumerate(categories)}
    table = np.zeros((len(pivot), len(categories)), dtype=int)
    for row_i, (_, row) in enumerate(pivot.iterrows()):
        for v in row:
            if pd.isna(v):
                continue
            table[row_i, cat_idx[v]] += 1
    return table


def rater_sensitivity_kappas(pivot: pd.DataFrame, judges: list[str], prompts: list[str]) -> dict:
    """pivot columns are 'judge::prompt'. Returns same-judge/diff-prompt (prompt
    sensitivity), same-prompt/diff-judge (judge sensitivity), and full-cross
    pairwise Cohen's kappa, plus Fleiss' kappa across all raters."""
    raters = [f"{j}::{p}" for j in judges for p in prompts]
    raters = [r for r in raters if r in pivot.columns]

    def kappa_between(r1, r2):
        sub = pivot[[r1, r2]].dropna()
        if len(sub) < 2:
            return None
        return cohen_kappa_score(sub[r1], sub[r2])

    prompt_sens = []
    per_judge_prompt_sens = {}
    for j in judges:
        pairs = [f"{j}::{p}" for p in prompts if f"{j}::{p}" in pivot.columns]
        ks = [k for a, b in combinations(pairs, 2) if (k := kappa_between(a, b)) is not None]
        per_judge_prompt_sens[j] = float(np.mean(ks)) if ks else None
        prompt_sens.extend(ks)

    judge_sens = []
    per_prompt_judge_sens = {}
    for p in prompts:
        pairs = [f"{j}::{p}" for j in judges if f"{j}::{p}" in pivot.columns]
        ks = [k for a, b in combinations(pairs, 2) if (k := kappa_between(a, b)) is not None]
        per_prompt_judge_sens[p] = float(np.mean(ks)) if ks else None
        judge_sens.extend(ks)

    full_pairs = [k for a, b in combinations(raters, 2) if (k := kappa_between(a, b)) is not None]

    complete = pivot[raters].dropna()
    fleiss = None
    if len(complete):
        cats = LEVEL_CATS if set(complete.stack().unique()) <= set(LEVEL_CATS) else LABEL_CATS
        table = counts_table(complete, cats)
        fleiss = fleiss_kappa(table)

    return {
        "n_items_any": len(pivot),
        "n_items_complete": len(complete),
        "mean_prompt_sensitivity_kappa": float(np.mean(prompt_sens)) if prompt_sens else None,
        "per_judge_prompt_sensitivity_kappa": per_judge_prompt_sens,
        "mean_judge_sensitivity_kappa": float(np.mean(judge_sens)) if judge_sens else None,
        "per_prompt_judge_sensitivity_kappa": per_prompt_judge_sens,
        "mean_full_cross_kappa": float(np.mean(full_pairs)) if full_pairs else None,
        "n_rater_pairs": len(full_pairs),
        "fleiss_kappa_all_raters": fleiss,
    }


def load_raw() -> pd.DataFrame:
    path = IN_DIR / "raw_judgments.jsonl"
    if not path.exists():
        raise SystemExit(f"Missing {path}; run scripts/judge_agreement_study.py first.")
    rows = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
    return pd.DataFrame(rows)


def analyze_claim_ambiguity(raw: pd.DataFrame, sample: pd.DataFrame, human: pd.DataFrame | None) -> dict:
    df = raw[raw["task"] == "claim_ambiguity"].copy()
    df = df[df["error"].isna()]
    df["rater"] = df["judge"] + "::" + df["prompt_variant"]

    pivot_level = df.pivot_table(index="claim_id", columns="rater", values="level", aggfunc="first")
    agreement = rater_sensitivity_kappas(pivot_level, JUDGES, CLAIM_PROMPTS)

    pivot_score = df.pivot_table(index="claim_id", columns="rater", values="ambiguity_score", aggfunc="first")
    gt = sample.set_index("claim_id")["ground_truth_ambiguous"].astype(int)
    vs_gt_rows = []
    for rater in pivot_score.columns:
        s = pivot_score[rater].dropna()
        y = gt.reindex(s.index).dropna()
        idx = s.index.intersection(y.index)
        if len(idx) < 3:
            continue
        corr = np.corrcoef(s.loc[idx], y.loc[idx])[0, 1]
        mean_amb_when_true = s.loc[idx][y.loc[idx] == 1].mean()
        mean_amb_when_false = s.loc[idx][y.loc[idx] == 0].mean()
        vs_gt_rows.append({
            "rater": rater, "n": len(idx), "pearson_r_vs_ground_truth_ambiguous": corr,
            "mean_score_when_ambiguous": mean_amb_when_true,
            "mean_score_when_not_ambiguous": mean_amb_when_false,
        })
    vs_gt = pd.DataFrame(vs_gt_rows)

    vs_human_rows = []
    if human is not None and not human.empty:
        h = human.dropna(subset=["human_ambiguity_0to2"]).copy()
        h["human_ambiguity_0to2"] = pd.to_numeric(h["human_ambiguity_0to2"], errors="coerce")
        h = h.dropna(subset=["human_ambiguity_0to2"])
        h["human_level"] = h["human_ambiguity_0to2"].map({0: "low", 1: "mid", 2: "high"})
        h = h.set_index("claim_id")
        rated_by = h["rated_by"].iloc[0] if len(h) else "unknown"
        for rater in pivot_level.columns:
            s = pivot_level[rater].dropna()
            idx = s.index.intersection(h.index)
            if len(idx) < 3:
                continue
            k = cohen_kappa_score(s.loc[idx], h.loc[idx, "human_level"])
            vs_human_rows.append({"rater": rater, "n": len(idx), "kappa_vs_human": k, "rated_by": rated_by})
    vs_human = pd.DataFrame(vs_human_rows)

    return {"agreement": agreement, "vs_ground_truth": vs_gt, "vs_human": vs_human}


def analyze_evidence_contradiction(raw: pd.DataFrame, sample: pd.DataFrame, human: pd.DataFrame | None) -> dict:
    df = raw[raw["task"] == "evidence_contradiction"].copy()
    df = df[df["error"].isna()]
    df["rater"] = df["judge"] + "::" + df["prompt_variant"]
    df["item_key"] = df["claim_id"].astype(str) + "::" + df["evidence_idx"].astype(str)

    pivot_label = df.pivot_table(index="item_key", columns="rater", values="label", aggfunc="first")
    agreement = rater_sensitivity_kappas(pivot_label, JUDGES, EVIDENCE_PROMPTS)

    # per-claim EC score per rater, then per-claim level, for human comparison
    per_claim_level: dict[str, dict[str, str]] = {}
    for rater in [f"{j}::{p}" for j in JUDGES for p in EVIDENCE_PROMPTS]:
        sub = df[df["rater"] == rater]
        for claim_id, g in sub.groupby("claim_id"):
            labels = [{"id": str(i), "text": "", "label": lbl} for i, lbl in enumerate(g["label"])]
            ec = compute_evidence_contradiction(claim="", evidence=labels)
            score = ec.get("evidence_contradiction_score")
            level = _ambiguity_level_from_ec(score) if score is not None else None
            per_claim_level.setdefault(claim_id, {})[rater] = level

    vs_human_rows = []
    if human is not None and not human.empty:
        h = human.dropna(subset=["human_contradiction_0to1"]).copy()
        h["human_contradiction_0to1"] = pd.to_numeric(h["human_contradiction_0to1"], errors="coerce")
        h = h.dropna(subset=["human_contradiction_0to1"])
        h["human_level"] = h["human_contradiction_0to1"].map(_ambiguity_level_from_ec)
        h = h.set_index("claim_id")
        rated_by = h["rated_by"].iloc[0] if len(h) else "unknown"
        raters = sorted({r for d in per_claim_level.values() for r in d})
        for rater in raters:
            pairs = [(cid, d[rater]) for cid, d in per_claim_level.items() if rater in d and d[rater] is not None]
            s = pd.Series({cid: lvl for cid, lvl in pairs})
            idx = s.index.intersection(h.index)
            if len(idx) < 3:
                continue
            k = cohen_kappa_score(s.loc[idx], h.loc[idx, "human_level"])
            vs_human_rows.append({"rater": rater, "n": len(idx), "kappa_vs_human": k, "rated_by": rated_by})
    vs_human = pd.DataFrame(vs_human_rows)

    return {"agreement": agreement, "vs_human": vs_human}


def _agreement_to_df(agreement: dict) -> pd.DataFrame:
    flat = {k: v for k, v in agreement.items() if not isinstance(v, dict)}
    row = pd.DataFrame([flat])
    per_judge = pd.DataFrame([agreement["per_judge_prompt_sensitivity_kappa"]]).add_prefix("prompt_sens_kappa__")
    per_prompt = pd.DataFrame([agreement["per_prompt_judge_sensitivity_kappa"]]).add_prefix("judge_sens_kappa__")
    return pd.concat([row, per_judge, per_prompt], axis=1)


def write_summary_report(claim_res: dict, ev_res: dict) -> None:
    lines = ["# Judge-agreement study: summary report", ""]
    lines.append("Addresses reviewer tKGD/Tpmi: agreement across judge models, prompt variants,")
    lines.append("and a human validation set, on a 100-claim LiveFact-500 subsample (the one")
    lines.append("dataset here with an explicit ambiguous/not-ambiguous ground-truth label).")
    lines.append("")

    a = claim_res["agreement"]
    lines.append("## Task 1: claim ambiguity judgment (0-1 score + low/mid/high level)")
    lines.append(f"- Raters: {len(JUDGES)} judges x {len(CLAIM_PROMPTS)} prompt variants = 9 raters, "
                  f"n={a['n_items_complete']}/{a['n_items_any']} claims with all 9 raters successful.")
    lines.append(f"- **Prompt-variant sensitivity** (same judge, different prompt), mean Cohen's kappa: "
                  f"{a['mean_prompt_sensitivity_kappa']:.3f}" if a['mean_prompt_sensitivity_kappa'] is not None else "n/a")
    for j, k in a["per_judge_prompt_sensitivity_kappa"].items():
        lines.append(f"  - {j}: {k:.3f}" if k is not None else f"  - {j}: n/a")
    lines.append(f"- **Judge-model sensitivity** (same prompt, different judge), mean Cohen's kappa: "
                  f"{a['mean_judge_sensitivity_kappa']:.3f}" if a['mean_judge_sensitivity_kappa'] is not None else "n/a")
    for p, k in a["per_prompt_judge_sensitivity_kappa"].items():
        lines.append(f"  - {p}: {k:.3f}" if k is not None else f"  - {p}: n/a")
    lines.append(f"- **Full cross** (all 36 rater pairs), mean Cohen's kappa: "
                  f"{a['mean_full_cross_kappa']:.3f}" if a['mean_full_cross_kappa'] is not None else "n/a")
    lines.append(f"- **Fleiss' kappa** across all 9 raters: "
                  f"{a['fleiss_kappa_all_raters']:.3f}" if a['fleiss_kappa_all_raters'] is not None else "n/a")
    lines.append("")

    vs_gt = claim_res["vs_ground_truth"]
    if not vs_gt.empty:
        lines.append("### Agreement with LiveFact's own ambiguous/not-ambiguous label")
        lines.append(f"- Mean Pearson r (ambiguity_score vs ground-truth ambiguous flag) across the 9 raters: "
                      f"{vs_gt['pearson_r_vs_ground_truth_ambiguous'].mean():.3f}")
        lines.append(f"- Mean score on ambiguous claims: {vs_gt['mean_score_when_ambiguous'].mean():.3f}, "
                      f"on non-ambiguous claims: {vs_gt['mean_score_when_not_ambiguous'].mean():.3f}")
        lines.append("")

    vs_human = claim_res["vs_human"]
    if not vs_human.empty:
        rated_by = vs_human["rated_by"].iloc[0]
        tag = " [PROXY -- Claude-generated stand-in, not yet real human annotation]" if rated_by == "claude_proxy" else ""
        lines.append(f"### Agreement with human validation subset (rated_by={rated_by}){tag}")
        lines.append(f"- n claims in validation subset with usable overlap: {int(vs_human['n'].max())}")
        lines.append(f"- Mean Cohen's kappa (rater level vs human level) across the 9 raters: "
                      f"{vs_human['kappa_vs_human'].mean():.3f}")
        lines.append("")

    a2 = ev_res["agreement"]
    lines.append("## Task 2: evidence-contradiction judgment (SUPPORT/CONTRADICT/UNRELATED per item)")
    lines.append(f"- Raters: {len(JUDGES)} judges x {len(EVIDENCE_PROMPTS)} prompt variants = 9 raters, "
                  f"n={a2['n_items_complete']}/{a2['n_items_any']} evidence items with all 9 raters successful.")
    lines.append(f"- **Prompt-variant sensitivity**, mean Cohen's kappa: "
                  f"{a2['mean_prompt_sensitivity_kappa']:.3f}" if a2['mean_prompt_sensitivity_kappa'] is not None else "n/a")
    lines.append(f"- **Judge-model sensitivity**, mean Cohen's kappa: "
                  f"{a2['mean_judge_sensitivity_kappa']:.3f}" if a2['mean_judge_sensitivity_kappa'] is not None else "n/a")
    lines.append(f"- **Full cross** mean Cohen's kappa: "
                  f"{a2['mean_full_cross_kappa']:.3f}" if a2['mean_full_cross_kappa'] is not None else "n/a")
    lines.append(f"- **Fleiss' kappa** across all 9 raters: "
                  f"{a2['fleiss_kappa_all_raters']:.3f}" if a2['fleiss_kappa_all_raters'] is not None else "n/a")
    lines.append("")

    vs_human2 = ev_res["vs_human"]
    if not vs_human2.empty:
        rated_by = vs_human2["rated_by"].iloc[0]
        tag = " [PROXY -- Claude-generated stand-in, not yet real human annotation]" if rated_by == "claude_proxy" else ""
        lines.append(f"### Agreement with human validation subset (rated_by={rated_by}){tag}")
        lines.append(f"- Mean Cohen's kappa (per-claim contradiction level vs human level) across the 9 raters: "
                      f"{vs_human2['kappa_vs_human'].mean():.3f}")
        lines.append("")

    lines.append("## Notes / caveats")
    lines.append("- Evidence used for the contradiction task is LiveFact's own provided evidence "
                  "(article titles + shared event context, capped at 5 items/claim), not any single "
                  "fact-checking system's retrieved evidence -- this study measures judge reliability "
                  "in general, independent of retrieval.")
    lines.append("- Kappa interpretation (Landis & Koch 1977): <0 poor, 0-.20 slight, .21-.40 fair, "
                  ".41-.60 moderate, .61-.80 substantial, .81-1.0 almost perfect.")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "summary_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {OUT_DIR / 'summary_report.md'}")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    raw = load_raw()
    sample = pd.read_csv(IN_DIR / "sample_100.csv")
    human_path = IN_DIR / "human_annotation_subset.csv"
    human = pd.read_csv(human_path) if human_path.exists() else None
    if human is not None:
        human = human[human["rated_by"].notna() & (human["rated_by"].astype(str).str.strip() != "")]

    claim_res = analyze_claim_ambiguity(raw, sample, human)
    ev_res = analyze_evidence_contradiction(raw, sample, human)

    _agreement_to_df(claim_res["agreement"]).to_csv(OUT_DIR / "claim_ambiguity_agreement.csv", index=False)
    claim_res["vs_ground_truth"].to_csv(OUT_DIR / "claim_ambiguity_vs_ground_truth.csv", index=False)
    claim_res["vs_human"].to_csv(OUT_DIR / "claim_ambiguity_vs_human.csv", index=False)
    _agreement_to_df(ev_res["agreement"]).to_csv(OUT_DIR / "evidence_contradiction_agreement.csv", index=False)
    ev_res["vs_human"].to_csv(OUT_DIR / "evidence_contradiction_vs_human.csv", index=False)

    write_summary_report(claim_res, ev_res)
    print(f"Wrote agreement tables -> {OUT_DIR}")


if __name__ == "__main__":
    main()
