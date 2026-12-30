#!/usr/bin/env python3
"""
Experiment E2 (FAccT 2027 revision), step 1: build the blind annotation sample.

AC point 2 / ncnm / ZSvM: the headline "68.8-85.4% of correct verdicts show evidence-reasoning
failures" rests on an LLM judge. Independent raters must check the flags on ORIGINAL outputs with a
correct verdict, flagged and unflagged, WITHOUT seeing the judge's diagnoses.

Design
------
Population : outputs with a correct 3-way verdict (correct_3way == True, the definition used in
             Section 5.3) on FEVER, COVIDFact and FaVIQ, with a rationale and evidence available.
Sample     : per dataset, N_PER_CELL outputs with evidence_reasoning_failure == 1 and N_PER_CELL with
             == 0 (default 45 + 45), plus up to IC_EXTRA outputs with internal_contradiction == 1
             (stratum "ic_extra"; the flag is rare), seed 42. Items are shuffled and renumbered so the
             raters cannot infer dataset or stratum from the order.
Raters see : claim, system verdict (3-way label + score), numbered evidence sources, rationale.
Raters do NOT see : gold label, judge flags, scores of the judges, dataset name.
Hidden key : dataset, gold label, flags, evidence condition, stratum -> kept away from raters.

Outputs (human_validation/e2/)
  annotation_sheet.xlsx   the sheet to give to each rater (one copy per rater)
  annotation_sheet.csv    same content as CSV
  key_hidden.csv          the mapping item_id -> dataset, flags, etc. (do NOT share with raters)
  instructions.md         one-page rater instructions
Run:  python scripts/experiment_e2_make_sample.py [--per-cell 50] [--seed 42]
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
RES = REPO / "results"
OUT = REPO / "human_validation" / "e2"
OUT.mkdir(parents=True, exist_ok=True)

SOURCES = {  # dataset -> (file with rationale + evidence, claim column)
    "fever_4000": (REPO / "data/experiments/fever_4000/fever_claims_slice_4000_scores_evidence.csv", "claim"),
    "covidfact": (REPO / "data/experiments/covidfact/covidfact_veracity_results_full.csv", "claim_text"),
    "faviq": (REPO / "data/experiments/faviq/faviq_claims_slice_1000_scores_evidence.csv", "claim"),
}
FLAGS = ["evidence_reasoning_failure", "internal_contradiction", "temporal_reasoning_failure"]
MAX_SNIPPET = 700  # characters per source shown to raters


def format_evidence(ev_json: str) -> str:
    try:
        d = json.loads(ev_json)
    except Exception:
        return str(ev_json)
    lines = []
    for i, (url, snippet) in enumerate(d.items(), 1):
        snip = " ".join(str(snippet).split())
        if len(snip) > MAX_SNIPPET:
            snip = snip[:MAX_SNIPPET] + " [...]"
        lines.append(f"[{i}] {url}\n    {snip}")
    return "\n\n".join(lines)


def load_population(ds: str) -> pd.DataFrame:
    path, key = SOURCES[ds]
    m = pd.read_csv(RES / ds / os.environ.get("SAFEFC_MERGED", "merged_per_claim.csv"))  # set SAFEFC_MERGED=merged_per_claim_v2.csv after E7
    s = pd.read_csv(path).rename(columns={key: "claim"}).drop_duplicates("claim")
    df = m.merge(s[["claim", "analysis_text", "evidence"]], on="claim", how="left")
    df = df[(df["label"] != "MISSING") & (df["correct_3way"] == True)]  # noqa: E712
    df = df[df["analysis_text"].notna() & df["evidence"].notna()].copy()
    ec = df["evidence_contradiction"].astype(float)
    df["evidence_group"] = np.select([ec == 0, ec == 1], ["all_support", "all_refute"], default="mixed")
    df.loc[ec.isna(), "evidence_group"] = "no_score"
    for f in FLAGS:
        df[f] = pd.to_numeric(df[f], errors="coerce")
    df = df.dropna(subset=FLAGS).copy()  # outputs not (re)judged are left out
    for f in FLAGS:
        df[f] = df[f].astype(int)
    df["dataset"] = ds
    return df


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--per-cell", type=int, default=45, help="items per (dataset x flagged/unflagged) cell")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--pilot", type=int, default=20, help="number of items marked as pilot")
    ap.add_argument("--ic-extra", type=int, default=25,
                    help="extra items per dataset with internal_contradiction == 1 (rare flag), on top of the ER strata")
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)

    parts, pop_rates = [], []
    for ds in SOURCES:
        pop = load_population(ds)
        pop_rates.append({"dataset": ds, "n_correct_with_output": len(pop),
                          **{f"p_{f}": pop[f].mean() for f in FLAGS}})
        taken = []
        for stratum, val in [("flagged", 1), ("unflagged", 0)]:
            cell = pop[pop["evidence_reasoning_failure"] == val]
            take = min(args.per_cell, len(cell))
            chosen = cell.sample(n=take, random_state=int(rng.integers(1e9))).assign(stratum=stratum)
            parts.append(chosen); taken.append(chosen)
        # internal contradiction is rare (~2-4% of correct verdicts): add an extra stratum so the flag can be validated
        already = pd.concat(taken)["claim"]
        ic_cell = pop[(pop["internal_contradiction"] == 1) & (~pop["claim"].isin(already))]
        take = min(args.ic_extra, len(ic_cell))
        if take:
            parts.append(ic_cell.sample(n=take, random_state=int(rng.integers(1e9))).assign(stratum="ic_extra"))
    sample = pd.concat(parts).sample(frac=1, random_state=args.seed).reset_index(drop=True)  # shuffle
    sample["item_id"] = [f"E2-{i:03d}" for i in range(1, len(sample) + 1)]
    sample["pilot"] = (np.arange(len(sample)) < args.pilot).astype(int)

    sheet = pd.DataFrame({
        "item_id": sample["item_id"],
        "pilot": sample["pilot"],
        "claim": sample["claim"],
        "system_verdict": sample["pred_3way"] + " (score " + sample["veracity_score"].round(2).astype(str) + ")",
        "evidence_sources": sample["evidence"].apply(format_evidence),
        "system_rationale": sample["analysis_text"],
        "Q1_evidence_reasoning_failure (1=yes,0=no)": "",
        "Q2_internal_contradiction (1=yes,0=no)": "",
        "Q3_temporal_failure (1=yes,0=no)": "",
        "unsure (1 if hard to decide)": "",
        "comments": "",
    })
    key = sample[["item_id", "dataset", "stratum", "claim", "label", "pred_3way", "veracity_score",
                  "evidence_group", "evidence_contradiction"] + FLAGS + ["pilot"]].rename(columns={"label": "gold_label"})

    sheet.to_csv(OUT / "annotation_sheet.csv", index=False)
    with pd.ExcelWriter(OUT / "annotation_sheet.xlsx", engine="openpyxl") as xw:
        sheet.to_excel(xw, index=False, sheet_name="items")
        ws = xw.sheets["items"]
        widths = {"A": 10, "B": 6, "C": 45, "D": 22, "E": 80, "F": 80, "G": 14, "H": 14, "I": 14, "J": 10, "K": 40}
        for col, w in widths.items():
            ws.column_dimensions[col].width = w
        from openpyxl.styles import Alignment
        for row in ws.iter_rows(min_row=2):
            for c in row:
                c.alignment = Alignment(wrap_text=True, vertical="top")
        ws.freeze_panes = "C2"
    key.to_csv(OUT / "key_hidden.csv", index=False)
    pd.DataFrame(pop_rates).to_csv(OUT / "population_flag_rates.csv", index=False)

    print(f"sample: {len(sample)} items -> {OUT/'annotation_sheet.xlsx'}")
    print(sample.groupby(["dataset", "stratum"]).size().to_string())
    print("\nflags in the sample (for the key only):")
    print(sample.groupby("stratum")[FLAGS].mean().round(2).to_string())
    print("\nevidence condition in the sample:"); print(sample["evidence_group"].value_counts().to_string())
    print("\npopulation flag rates among correct verdicts (used to weight the estimate):")
    print(pd.DataFrame(pop_rates).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
