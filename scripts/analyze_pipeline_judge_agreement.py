#!/usr/bin/env python3
"""Analyze agreement for pipeline_judge_agreement runs.

Reads:
  <in-dir>/raw_judgments.jsonl
  <in-dir>/sample_100.csv

Writes (to out-dir):
  <task>_agreement.csv for each task
  summary_report.md
"""
from __future__ import annotations

import argparse
import json
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score

TASKS = ["claim_ambiguity", "evidence_ambiguity", "grounding_ambiguity", "reasoning_ambiguity"]
LEVEL_CATS = ["low", "mid", "high"]


def fleiss_kappa(table: np.ndarray) -> float:
    n_items, _ = table.shape
    n_raters = table.sum(axis=1)
    if len(n_raters) == 0 or not np.all(n_raters == n_raters[0]):
        return float("nan")
    n = n_raters[0]
    if n <= 1:
        return float("nan")
    p_j = table.sum(axis=0) / (n_items * n)
    P_i = (np.sum(table**2, axis=1) - n) / (n * (n - 1))
    P_bar = P_i.mean()
    P_e_bar = np.sum(p_j**2)
    if P_e_bar >= 1.0:
        return 1.0
    return (P_bar - P_e_bar) / (1 - P_e_bar)


def counts_table(pivot: pd.DataFrame, categories: list[str]) -> np.ndarray:
    idx = {c: i for i, c in enumerate(categories)}
    out = np.zeros((len(pivot), len(categories)), dtype=int)
    for row_i, (_, row) in enumerate(pivot.iterrows()):
        for v in row:
            if pd.isna(v):
                continue
            out[row_i, idx[str(v)]] += 1
    return out


def split_rater(rater: str) -> tuple[str, str]:
    if "::" not in rater:
        return rater, ""
    a, b = rater.split("::", 1)
    return a, b


def rater_sensitivity_kappas(pivot: pd.DataFrame) -> dict:
    raters = list(pivot.columns)
    judges = sorted({split_rater(r)[0] for r in raters})
    prompts = sorted({split_rater(r)[1] for r in raters})

    def kappa_between(r1: str, r2: str) -> float | None:
        sub = pivot[[r1, r2]].dropna()
        if len(sub) < 2:
            return None
        return float(cohen_kappa_score(sub[r1], sub[r2]))

    prompt_sens: list[float] = []
    per_judge_prompt: dict[str, float | None] = {}
    for j in judges:
        jr = [r for r in raters if split_rater(r)[0] == j]
        ks = [k for a, b in combinations(jr, 2) if (k := kappa_between(a, b)) is not None]
        per_judge_prompt[j] = float(np.mean(ks)) if ks else None
        prompt_sens.extend(ks)

    judge_sens: list[float] = []
    per_prompt_judge: dict[str, float | None] = {}
    for p in prompts:
        pr = [r for r in raters if split_rater(r)[1] == p]
        ks = [k for a, b in combinations(pr, 2) if (k := kappa_between(a, b)) is not None]
        per_prompt_judge[p] = float(np.mean(ks)) if ks else None
        judge_sens.extend(ks)

    full_pairs = [k for a, b in combinations(raters, 2) if (k := kappa_between(a, b)) is not None]
    complete = pivot.dropna()
    fk = None
    if len(complete):
        fk = float(fleiss_kappa(counts_table(complete, LEVEL_CATS)))

    return {
        "n_items_any": len(pivot),
        "n_items_complete": len(complete),
        "n_judges": len(judges),
        "n_prompts": len(prompts),
        "n_raters": len(raters),
        "mean_prompt_sensitivity_kappa": float(np.mean(prompt_sens)) if prompt_sens else None,
        "mean_judge_sensitivity_kappa": float(np.mean(judge_sens)) if judge_sens else None,
        "mean_full_cross_kappa": float(np.mean(full_pairs)) if full_pairs else None,
        "n_rater_pairs": len(full_pairs),
        "fleiss_kappa_all_raters": fk,
        "per_judge_prompt_sensitivity_kappa": per_judge_prompt,
        "per_prompt_judge_sensitivity_kappa": per_prompt_judge,
    }


def _agreement_to_df(a: dict) -> pd.DataFrame:
    flat = {k: v for k, v in a.items() if not isinstance(v, dict)}
    row = pd.DataFrame([flat])
    pj = pd.DataFrame([a["per_judge_prompt_sensitivity_kappa"]]).add_prefix("prompt_sens_kappa__")
    pp = pd.DataFrame([a["per_prompt_judge_sensitivity_kappa"]]).add_prefix("judge_sens_kappa__")
    return pd.concat([row, pj, pp], axis=1)


def summarize_score_spread(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for task in TASKS:
        sub = df[(df["task"] == task) & (df["error"].isna())].copy()
        if sub.empty:
            continue
        rows.append({
            "task": task,
            "n_rows": len(sub),
            "mean_score": pd.to_numeric(sub["ambiguity_score"], errors="coerce").mean(),
            "std_score": pd.to_numeric(sub["ambiguity_score"], errors="coerce").std(),
            "frac_low": (sub["level"] == "low").mean(),
            "frac_mid": (sub["level"] == "mid").mean(),
            "frac_high": (sub["level"] == "high").mean(),
        })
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
    parser.add_argument("--in-dir", required=True, help="Experiment input dir containing raw_judgments.jsonl")
    parser.add_argument("--out-dir", required=True, help="Result output dir")
    args = parser.parse_args()

    in_dir = Path(args.in_dir)
    out_dir = Path(args.out_dir)
    raw_path = in_dir / "raw_judgments.jsonl"
    sample_path = in_dir / "sample_100.csv"
    if not raw_path.exists():
        raise SystemExit(f"Missing {raw_path}")
    if not sample_path.exists():
        raise SystemExit(f"Missing {sample_path}")

    rows = [json.loads(l) for l in raw_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    raw = pd.DataFrame(rows)
    sample = pd.read_csv(sample_path)
    sample_n = len(sample)

    out_dir.mkdir(parents=True, exist_ok=True)
    summary_lines = ["# Pipeline judge-agreement summary", ""]
    summary_lines.append(f"Input dir: `{in_dir}`")
    summary_lines.append(f"Claims in sample: **{sample_n}**")
    summary_lines.append("")

    spread = summarize_score_spread(raw)
    if not spread.empty:
        spread.to_csv(out_dir / "score_spread_by_task.csv", index=False)
        summary_lines.append("## Score spread by task")
        summary_lines.append("")
        summary_lines.append(df_to_md(spread))
        summary_lines.append("")

    for task in TASKS:
        df = raw[(raw["task"] == task) & (raw["error"].isna())].copy()
        if df.empty:
            continue
        df["rater"] = df["judge"].astype(str) + "::" + df["prompt_variant"].astype(str)
        pivot = df.pivot_table(index="claim_id", columns="rater", values="level", aggfunc="first")
        ag = rater_sensitivity_kappas(pivot)
        ag_df = _agreement_to_df(ag)
        ag_df.to_csv(out_dir / f"{task}_agreement.csv", index=False)

        summary_lines.append(f"## {task}")
        summary_lines.append("")
        summary_lines.append(
            f"- Raters: {ag['n_judges']} judges x {ag['n_prompts']} prompts = {ag['n_raters']}; "
            f"complete items: {ag['n_items_complete']}/{ag['n_items_any']}."
        )
        summary_lines.append(
            f"- Mean prompt-sensitivity kappa: {ag['mean_prompt_sensitivity_kappa']:.3f}"
            if ag["mean_prompt_sensitivity_kappa"] is not None else "- Mean prompt-sensitivity kappa: n/a"
        )
        summary_lines.append(
            f"- Mean judge-sensitivity kappa: {ag['mean_judge_sensitivity_kappa']:.3f}"
            if ag["mean_judge_sensitivity_kappa"] is not None else "- Mean judge-sensitivity kappa: n/a"
        )
        summary_lines.append(
            f"- Mean full-cross kappa: {ag['mean_full_cross_kappa']:.3f}"
            if ag["mean_full_cross_kappa"] is not None else "- Mean full-cross kappa: n/a"
        )
        summary_lines.append(
            f"- Fleiss' kappa: {ag['fleiss_kappa_all_raters']:.3f}"
            if ag["fleiss_kappa_all_raters"] is not None else "- Fleiss' kappa: n/a"
        )
        summary_lines.append("")

    (out_dir / "summary_report.md").write_text("\n".join(summary_lines) + "\n", encoding="utf-8")
    print(f"Wrote analysis outputs to {out_dir}")


if __name__ == "__main__":
    main()
