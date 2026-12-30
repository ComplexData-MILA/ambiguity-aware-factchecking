#!/usr/bin/env python3
"""
Experiment E1 (FAccT 2027 revision): refutation share vs. source disagreement.

The published evidence-contradiction score is
    EC = n_contradict / n_relevant            (= "refutation share")
It measures how much the relevant evidence refutes the claim, not whether the
sources disagree with each other. A disagreement score is a function of EC:
    dis = 2 * min(EC, 1 - EC)                 (= "source disagreement")
    0 = all relevant sources agree (all support, or all refute); 1 = half / half.

Tertiles on `dis` are degenerate (most claims have dis = 0), so claims are
grouped into three natural evidence conditions:
    all_support : EC == 0
    mixed       : 0 < EC < 1
    all_refute  : EC == 1

Reads   results/<dataset>/merged_per_claim.csv  (no LLM calls, nothing re-run)
Writes  results/<dataset>/e1_*.csv  and  results/cross_dataset/e1_summary.{md,tex,csv}

Run:    python scripts/experiment_e1_disagreement.py
"""
from __future__ import annotations

import math
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, norm

REPO = Path(__file__).resolve().parents[1]
RES = REPO / "results"
OUT_X = RES / "cross_dataset"
OUT_X.mkdir(parents=True, exist_ok=True)

DATASETS = {"fever_4000": "FEVER", "covidfact": "COVIDFact", "faviq": "FaVIQ"}
GROUPS = ["all_support", "mixed", "all_refute"]
GROUP_LABEL = {"all_support": "All support", "mixed": "Mixed", "all_refute": "All refute"}
LABEL_ORDER = ["SUPPORTS", "REFUTES", "NOT ENOUGH INFO"]

# outcome column -> (pretty name, restrict to SUPPORTS/REFUTES rows?)
OUTCOMES = [
    ("internal_contradiction", "Internal contradiction", False),
    ("temporal_reasoning_failure", "Temporal-reasoning failure", False),
    ("evidence_reasoning_failure", "Evidence-reasoning failure", False),
    ("instruction_ambiguity", "Instruction non-compliance", False),
    ("abstention_proxy", "Abstention proxy", False),
    ("gold_accuracy", "Gold-label accuracy (binary, S/R claims)", True),
]
CONTRASTS = [
    ("disagreement", "Disagreement effect (mixed - all support)", "mixed", "all_support"),
    ("refutation", "Refutation effect (all refute - all support)", "all_refute", "all_support"),
]
Z = norm.ppf(0.975)


# ---------- statistics ---------- #

def wilson(k: int, n: int) -> tuple[float, float, float]:
    if n == 0:
        return float("nan"), float("nan"), float("nan")
    p = k / n
    denom = 1 + Z * Z / n
    centre = (p + Z * Z / (2 * n)) / denom
    half = Z * math.sqrt(p * (1 - p) / n + Z * Z / (4 * n * n)) / denom
    return p, centre - half, centre + half


def newcombe_diff(k1: int, n1: int, k2: int, n2: int) -> tuple[float, float, float]:
    """Difference p1 - p2 with Newcombe (1998) hybrid-Wilson 95% CI."""
    if n1 == 0 or n2 == 0:
        return float("nan"), float("nan"), float("nan")
    p1, l1, u1 = wilson(k1, n1)
    p2, l2, u2 = wilson(k2, n2)
    d = p1 - p2
    lo = d - math.sqrt((p1 - l1) ** 2 + (u2 - p2) ** 2)
    hi = d + math.sqrt((u1 - p1) ** 2 + (p2 - l2) ** 2)
    return d, lo, hi


def two_prop_p(k1: int, n1: int, k2: int, n2: int) -> float:
    if n1 == 0 or n2 == 0:
        return float("nan")
    p = (k1 + k2) / (n1 + n2)
    if p in (0.0, 1.0):
        return 1.0
    se = math.sqrt(p * (1 - p) * (1 / n1 + 1 / n2))
    z = (k1 / n1 - k2 / n2) / se
    return 2 * (1 - norm.cdf(abs(z)))


def stars(p: float) -> str:
    if pd.isna(p):
        return ""
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    if p < 0.1:
        return "†"
    return ""


def chi2_v(ct: pd.DataFrame) -> tuple[float, int, float, float, int]:
    chi2, p, dof, _ = chi2_contingency(ct.to_numpy(), correction=False)
    n = int(ct.to_numpy().sum())
    k = min(ct.shape[0] - 1, ct.shape[1] - 1)
    return chi2, dof, p, math.sqrt(chi2 / n / k), n


# ---------- data ---------- #

def load(ds: str) -> tuple[pd.DataFrame, int]:
    df = pd.read_csv(RES / ds / os.environ.get("SAFEFC_MERGED", "merged_per_claim.csv"))  # set SAFEFC_MERGED=merged_per_claim_v2.csv after E7
    df = df[df["label"] != "MISSING"].copy()
    n_before = len(df)
    df = df[df["evidence_contradiction"].notna()].copy()
    ec = df["evidence_contradiction"].astype(float)
    df["refutation_share"] = ec
    df["disagreement"] = 2 * np.minimum(ec, 1 - ec)
    df["evidence_group"] = np.select([ec == 0, ec == 1], ["all_support", "all_refute"], default="mixed")
    df["disagreement_group"] = np.where(df["disagreement"] > 0, "mixed", "unanimous")
    df["abstention_proxy"] = (df["pred_3way"] == "NOT ENOUGH INFO").astype(int)
    df["gold_accuracy"] = df["correct_binary_supref"].astype(int)
    for col, _, _ in OUTCOMES:
        df[col] = df[col].astype(float)
    return df, n_before - len(df)


# ---------- tables ---------- #

def group_summary(df: pd.DataFrame, pretty: str, n_excl: int) -> pd.DataFrame:
    rows = []
    for g in GROUPS:
        sub = df[df["evidence_group"] == g]
        rows.append({"dataset": pretty, "evidence_group": g, "n": len(sub), "pct": 100 * len(sub) / len(df),
                     "mean_refutation_share": sub["refutation_share"].mean(),
                     "mean_disagreement": sub["disagreement"].mean(),
                     "pct_REFUTES": 100 * (sub["label"] == "REFUTES").mean()})
    rows.append({"dataset": pretty, "evidence_group": "all", "n": len(df), "pct": 100.0,
                 "mean_refutation_share": df["refutation_share"].mean(),
                 "mean_disagreement": df["disagreement"].mean(),
                 "pct_REFUTES": 100 * (df["label"] == "REFUTES").mean(),
                 "n_excluded_no_score": n_excl})
    return pd.DataFrame(rows)


def label_association(df: pd.DataFrame, pretty: str) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    rows, tables = [], {}
    specs = [
        ("evidence_group (3 groups)", "evidence_group", GROUPS),
        ("disagreement_group (unanimous vs mixed)", "disagreement_group", ["unanimous", "mixed"]),
        ("published evidence_stratum (unknown excluded)", "evidence_stratum", ["low", "mid", "high"]),
    ]
    for name, col, order in specs:
        ct = pd.crosstab(df["label"], df[col])
        ct = ct.loc[[l for l in LABEL_ORDER if l in ct.index], [c for c in order if c in ct.columns]]
        chi2, dof, p, v, n = chi2_v(ct)
        rows.append({"dataset": pretty, "grouping": name, "n": n, "chi2": chi2, "dof": dof, "p": p, "cramers_v": v})
        tables[name] = ct
    return pd.DataFrame(rows), tables


def rates_and_contrasts(df: pd.DataFrame, pretty: str, label_filter: str | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Per-group rates with Wilson CI, and the two contrasts with Newcombe CI and p."""
    rate_rows, contrast_rows = [], []
    for col, name, sr_only in OUTCOMES:
        d = df if label_filter is None else df[df["label"] == label_filter]
        if sr_only:
            d = d[d["label"].isin(["SUPPORTS", "REFUTES"])]
        counts = {}
        for g in GROUPS:
            sub = d[d["evidence_group"] == g][col].dropna()
            k, n = int(sub.sum()), int(len(sub))
            counts[g] = (k, n)
            p, lo, hi = wilson(k, n)
            rate_rows.append({"dataset": pretty, "label": label_filter or "all", "outcome": name, "group": g,
                              "n": n, "k": k, "rate_pct": 100 * p, "ci_low_pct": 100 * lo, "ci_high_pct": 100 * hi})
        for cid, cname, a, b in CONTRASTS:
            k1, n1 = counts[a]
            k2, n2 = counts[b]
            diff, lo, hi = newcombe_diff(k1, n1, k2, n2)
            p = two_prop_p(k1, n1, k2, n2)
            contrast_rows.append({"dataset": pretty, "label": label_filter or "all", "outcome": name, "contrast": cid,
                                  "group_a": a, "n_a": n1, "rate_a_pct": 100 * k1 / n1 if n1 else float("nan"),
                                  "group_b": b, "n_b": n2, "rate_b_pct": 100 * k2 / n2 if n2 else float("nan"),
                                  "diff_pp": 100 * diff, "ci_low_pp": 100 * lo, "ci_high_pp": 100 * hi,
                                  "p": p, "stars": stars(p)})
        # published contrast for reference (high - low on the published strata)
        if label_filter is None:
            hi_ = d[d["evidence_stratum"] == "high"][col].dropna()
            lo_ = d[d["evidence_stratum"] == "low"][col].dropna()
            k1, n1, k2, n2 = int(hi_.sum()), len(hi_), int(lo_.sum()), len(lo_)
            diff, lo, hi = newcombe_diff(k1, n1, k2, n2)
            p = two_prop_p(k1, n1, k2, n2)
            contrast_rows.append({"dataset": pretty, "label": "all", "outcome": name, "contrast": "published_high_minus_low",
                                  "group_a": "high", "n_a": n1, "rate_a_pct": 100 * k1 / n1 if n1 else float("nan"),
                                  "group_b": "low", "n_b": n2, "rate_b_pct": 100 * k2 / n2 if n2 else float("nan"),
                                  "diff_pp": 100 * diff, "ci_low_pp": 100 * lo, "ci_high_pp": 100 * hi,
                                  "p": p, "stars": stars(p)})
    return pd.DataFrame(rate_rows), pd.DataFrame(contrast_rows)


def tex_cell(v: str) -> str:
    """'+24.6***' -> '+24.6$^{***}$', '+5.4†' -> '+5.4$^{\\dagger}$'."""
    num = v.rstrip("*†")
    suf = v[len(num):]
    if not suf:
        return num
    sup = "\\dagger" if suf == "†" else suf  # no backslash inside the f-string braces (Python < 3.12)
    return f"{num}$^{{{sup}}}$"


GROUPING_TEX = {
    "disagreement_group (unanimous vs mixed)": "Source disagreement (unanimous vs.\\ mixed)",
    "evidence_group (3 groups)": "Evidence condition (all support / mixed / all refute)",
    "published evidence_stratum (unknown excluded)": "Refutation share, tertiles (published strata)",
}

# ---------- formatting ---------- #

def fmt_ct(ct: pd.DataFrame) -> str:
    t = ct.copy()
    t["Total"] = t.sum(axis=1)
    t.loc["Total"] = t.sum(axis=0)
    return t.to_string()


def md_table(df: pd.DataFrame, cols: list[str], headers: list[str], fmts: list[str]) -> str:
    lines = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    for _, r in df.iterrows():
        cells = []
        for c, f in zip(cols, fmts):
            v = r[c]
            cells.append(f.format(v) if not (isinstance(v, float) and pd.isna(v)) else "")
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def wide_contrast_table(contrasts: pd.DataFrame, contrast_id: str) -> pd.DataFrame:
    """Outcome x dataset table of 'diff stars' strings (paper Table 4 style)."""
    sub = contrasts[(contrasts["contrast"] == contrast_id) & (contrasts["label"] == "all")]
    out = {}
    for _, r in sub.iterrows():
        out.setdefault(r["outcome"], {})[r["dataset"]] = f"{r['diff_pp']:+.1f}{r['stars']}"
    order = [name for _, name, _ in OUTCOMES]
    return pd.DataFrame(out).T.reindex(order)[list(DATASETS.values())]


def main() -> None:
    all_summary, all_assoc, all_rates, all_contrasts = [], [], [], []
    md = ["# Experiment E1: refutation share vs. source disagreement\n",
          "Groups: all_support (EC = 0), mixed (0 < EC < 1), all_refute (EC = 1). "
          "dis = 2·min(EC, 1−EC). Stars: *** p<0.001, ** p<0.01, * p<0.05, † p<0.1 (two-proportion z-test). "
          "CIs: Wilson (rates), Newcombe (differences).\n"]
    tex = ["% Experiment E1 tables. Generated by scripts/experiment_e1_disagreement.py\n"]

    for ds, pretty in DATASETS.items():
        df, n_excl = load(ds)
        out_dir = RES / ds
        print(f"\n===== {pretty}: N = {len(df)} (excluded without evidence score: {n_excl}) =====")

        summ = group_summary(df, pretty, n_excl)
        assoc, tables = label_association(df, pretty)
        rates, contrasts = rates_and_contrasts(df, pretty)

        summ.to_csv(out_dir / "e1_evidence_groups_summary.csv", index=False)
        assoc.to_csv(out_dir / "e1_table2_v2.csv", index=False)
        rates.to_csv(out_dir / "e1_table4_v2_rates.csv", index=False)
        contrasts.to_csv(out_dir / "e1_table4_v2_contrasts.csv", index=False)
        all_summary.append(summ); all_assoc.append(assoc); all_rates.append(rates); all_contrasts.append(contrasts)

        print("-- group sizes and means"); print(summ.round(3).to_string(index=False))
        print("-- label association"); print(assoc.round(4).to_string(index=False))
        for name, ct in tables.items():
            print(f"-- contingency: label x {name}"); print(fmt_ct(ct))
        print("-- rates per group (%)")
        piv = rates.pivot(index="outcome", columns="group", values="rate_pct")[GROUPS].round(1)
        piv_n = rates.pivot(index="outcome", columns="group", values="n")[GROUPS]
        print(piv.to_string()); print("n per group:"); print(piv_n.to_string())
        print("-- contrasts (pp)")
        print(contrasts[["outcome", "contrast", "diff_pp", "ci_low_pp", "ci_high_pp", "p", "stars"]].round(4).to_string(index=False))

        # markdown per dataset
        md.append(f"## {pretty} (N = {len(df):,}; {n_excl} claims without an evidence score excluded)\n")
        md.append("**Label association (Table 2 v2)**\n")
        md.append(md_table(assoc, ["grouping", "n", "chi2", "dof", "p", "cramers_v"],
                           ["Grouping", "N", "χ²", "df", "p", "V"], ["{}", "{:,}", "{:.1f}", "{}", "{:.2e}", "{:.3f}"]) + "\n")
        for name, ct in tables.items():
            t = ct.copy(); t["Total"] = t.sum(axis=1); t.loc["Total"] = t.sum(axis=0)
            md.append(f"Label × {name}:\n\n" + t.to_markdown() + "\n")
        md.append("**Rates per evidence group (%, Table 4 v2)**\n")
        piv2 = piv.copy(); piv2.columns = [f"{GROUP_LABEL[g]} (n={int(piv_n.iloc[0][g])})" for g in GROUPS]
        md.append(piv2.to_markdown() + "\n")
        md.append("**Contrasts (percentage points, 95% CI, p)**\n")
        c = contrasts[contrasts["label"] == "all"].copy()
        c["ci"] = c.apply(lambda r: f"[{r['ci_low_pp']:+.1f}, {r['ci_high_pp']:+.1f}]", axis=1)
        c["p"] = c["p"].apply(lambda x: "<1e-16" if x < 1e-16 else f"{x:.2e}" if x < 0.001 else f"{x:.3f}")
        md.append(md_table(c, ["outcome", "contrast", "diff_pp", "ci", "p", "stars"],
                           ["Outcome", "Contrast", "Δ pp", "95% CI", "p", ""], ["{}", "{}", "{:+.1f}", "{}", "{}", "{}"]) + "\n")

    summary = pd.concat(all_summary); assoc = pd.concat(all_assoc)
    rates = pd.concat(all_rates); contrasts = pd.concat(all_contrasts)
    summary.to_csv(OUT_X / "e1_evidence_groups_summary.csv", index=False)
    assoc.to_csv(OUT_X / "e1_table2_v2.csv", index=False)
    rates.to_csv(OUT_X / "e1_table4_v2_rates.csv", index=False)
    contrasts.to_csv(OUT_X / "e1_table4_v2_contrasts.csv", index=False)

    # ----- paper-ready wide tables ----- #
    print("\n===== PAPER TABLE: Table 2 v2 (Cramér's V with gold label) =====")
    t2 = assoc.pivot(index="grouping", columns="dataset", values="cramers_v")[list(DATASETS.values())].round(3)
    print(t2.to_string())
    print("\n===== PAPER TABLE: Table 4 v2, evidence side (pp change) =====")
    wide = {}
    for cid, cname, _, _ in CONTRASTS + [("published_high_minus_low", "Published (high - low)", "", "")]:
        w = wide_contrast_table(contrasts, cid)
        wide[cid] = w
        print(f"\n{cname}"); print(w.to_string())

    md.append("## Paper-ready tables\n")
    md.append("**Table 2 v2 — Cramér's V with the gold label**\n\n" + t2.to_markdown() + "\n")
    for cid, cname, _, _ in CONTRASTS + [("published_high_minus_low", "Published (high - low)", "", "")]:
        md.append(f"**Table 4 v2 — {cname}, percentage points**\n\n" + wide[cid].to_markdown() + "\n")
    (OUT_X / "e1_summary.md").write_text("\n".join(md))

    # LaTeX: Table 4 v2 (two contrasts) and Table 2 v2
    tex.append("\\begin{table}[t]\n\\centering\n\\caption{Evidence-side effects, percentage-point change relative to claims whose relevant sources all support the claim. "
               "Disagreement effect: mixed evidence vs.\\ all-support. Refutation effect: all-refute vs.\\ all-support. "
               "$^{***}p<0.001$, $^{**}p<0.01$, $^{*}p<0.05$, $^{\\dagger}p<0.1$ (two-proportion $z$-test).}\n\\label{tab:e1-table4}\n"
               "\\begin{tabular}{l" + "r" * len(DATASETS) + "}\n\\toprule\n & " + " & ".join(DATASETS.values()) + " \\\\\n\\midrule")
    for cid, cname, _, _ in CONTRASTS:
        tex.append(f"\\multicolumn{{{len(DATASETS)+1}}}{{l}}{{\\textit{{{cname}}}}} \\\\")
        for outcome, row in wide[cid].iterrows():
            tex.append(f"\\quad {outcome} & " + " & ".join(tex_cell(str(v)) for v in row.values) + " \\\\")
    tex.append("\\bottomrule\n\\end{tabular}\n\\end{table}\n")
    tex.append("\\begin{table}[t]\n\\centering\n\\caption{Association of evidence groupings with gold labels (Cram\\'er's $V$). "
               "Source disagreement is nearly independent of the label; refutation share is not.}\n\\label{tab:e1-table2}\n"
               "\\begin{tabular}{l" + "r" * len(DATASETS) + "}\n\\toprule\nGrouping & " + " & ".join(DATASETS.values()) + " \\\\\n\\midrule")
    for grouping, row in t2.iterrows():
        tex.append(f"{GROUPING_TEX.get(grouping, grouping)} & " + " & ".join(f"{v:.3f}" for v in row.values) + " \\\\")
    tex.append("\\bottomrule\n\\end{tabular}\n\\end{table}\n")
    (OUT_X / "e1_summary.tex").write_text("\n".join(tex))
    print(f"\nWrote per-dataset e1_*.csv under results/<dataset>/ and e1_summary.{{md,tex,csv}} under {OUT_X}")


if __name__ == "__main__":
    main()
