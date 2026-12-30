#!/usr/bin/env python3
"""
Experiment E3 (FAccT 2027 revision): evidence-side effects inside each gold label.

Reviewer ncnm / AC point 3: the evidence strata contain different proportions of
gold labels, so the Table 4 differences may partly reflect label composition.
This script repeats the two E1 contrasts separately within each gold label
(SUPPORTS, REFUTES, NOT ENOUGH INFO where present) and adds a
Cochran-Mantel-Haenszel (CMH) test that pools the label-specific 2x2 tables:

    disagreement effect : mixed      vs. all_support
    refutation effect   : all_refute vs. all_support

For every dataset x outcome x contrast it reports, per label: n per group, rates,
difference in percentage points with Newcombe 95% CI and p-value; and pooled
across labels: Mantel-Haenszel odds ratio with Robins-Breslow-Greenland 95% CI
and the CMH chi-square p-value (df = 1).

Reads   results/<dataset>/merged_per_claim.csv   (no LLM calls)
Writes  results/<dataset>/e3_*.csv and results/cross_dataset/e3_summary.{md,tex}
Run:    python scripts/experiment_e3_within_label.py
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import pandas as pd
from scipy.stats import chi2 as chi2_dist

sys.path.insert(0, str(Path(__file__).resolve().parent))
from experiment_e1_disagreement import (  # noqa: E402
    CONTRASTS, DATASETS, GROUPS, LABEL_ORDER, OUTCOMES, RES, OUT_X,
    load, newcombe_diff, stars, two_prop_p, wilson,
)

Z = 1.959964


# ---------- Mantel-Haenszel ---------- #

def mantel_haenszel(tables: list[tuple[int, int, int, int]]) -> dict[str, float]:
    """tables: list of (a, b, c, d) per stratum; rows = group A / group B, cols = outcome 1 / 0.
    Returns MH odds ratio (A vs B), RBG 95% CI, CMH chi-square and p (df = 1)."""
    R = S = 0.0
    sPR = sPSQR = sQS = 0.0
    num = var = 0.0
    used = 0
    for a, b, c, d in tables:
        n = a + b + c + d
        if n < 2:
            continue
        used += 1
        r_i, s_i = a * d / n, b * c / n
        p_i, q_i = (a + d) / n, (b + c) / n
        R += r_i; S += s_i
        sPR += p_i * r_i; sPSQR += p_i * s_i + q_i * r_i; sQS += q_i * s_i
        row1, row2, col1, col2 = a + b, c + d, a + c, b + d
        num += a - row1 * col1 / n
        var += row1 * row2 * col1 * col2 / (n * n * (n - 1))
    if used == 0 or S == 0 or R == 0 or var == 0:
        return {"mh_or": float("nan"), "or_ci_low": float("nan"), "or_ci_high": float("nan"),
                "cmh_chi2": float("nan"), "cmh_p": float("nan"), "n_strata": used}
    or_mh = R / S
    v = sPR / (2 * R * R) + sPSQR / (2 * R * S) + sQS / (2 * S * S)
    lo, hi = math.exp(math.log(or_mh) - Z * math.sqrt(v)), math.exp(math.log(or_mh) + Z * math.sqrt(v))
    stat = num * num / var
    p = float(chi2_dist.sf(stat, 1))
    return {"mh_or": or_mh, "or_ci_low": lo, "or_ci_high": hi, "cmh_chi2": stat, "cmh_p": p, "n_strata": used}


# ---------- analysis ---------- #

def within_label(df: pd.DataFrame, pretty: str) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    labels = [l for l in LABEL_ORDER if l in df["label"].unique()]
    rate_rows, contrast_rows, cmh_rows = [], [], []
    for col, name, sr_only in OUTCOMES:
        use_labels = [l for l in labels if not sr_only or l in ("SUPPORTS", "REFUTES")]
        for cid, cname, ga, gb in CONTRASTS:
            tables = []
            for lab in use_labels:
                d = df[df["label"] == lab]
                counts = {}
                for g in (ga, gb):
                    s = d[d["evidence_group"] == g][col].dropna()
                    counts[g] = (int(s.sum()), int(len(s)))
                (k1, n1), (k2, n2) = counts[ga], counts[gb]
                for g, (k, n) in counts.items():
                    p, lo, hi = wilson(k, n)
                    rate_rows.append({"dataset": pretty, "label": lab, "outcome": name, "contrast": cid, "group": g,
                                      "n": n, "k": k, "rate_pct": 100 * p, "ci_low_pct": 100 * lo, "ci_high_pct": 100 * hi})
                diff, lo, hi = newcombe_diff(k1, n1, k2, n2)
                p = two_prop_p(k1, n1, k2, n2)
                contrast_rows.append({"dataset": pretty, "label": lab, "outcome": name, "contrast": cid,
                                      "group_a": ga, "n_a": n1, "rate_a_pct": 100 * k1 / n1 if n1 else float("nan"),
                                      "group_b": gb, "n_b": n2, "rate_b_pct": 100 * k2 / n2 if n2 else float("nan"),
                                      "diff_pp": 100 * diff, "ci_low_pp": 100 * lo, "ci_high_pp": 100 * hi,
                                      "p": p, "stars": stars(p)})
                tables.append((k1, n1 - k1, k2, n2 - k2))
            mh = mantel_haenszel(tables)
            cmh_rows.append({"dataset": pretty, "outcome": name, "contrast": cid, "labels_pooled": "+".join(use_labels), **mh,
                             "stars": stars(mh["cmh_p"])})
    return pd.DataFrame(rate_rows), pd.DataFrame(contrast_rows), pd.DataFrame(cmh_rows)


# ---------- formatting ---------- #

def tex_num(v: str) -> str:
    num = v.rstrip("*†"); suf = v[len(num):]
    if not suf:
        return num
    return num + "$^{" + ("\\dagger" if suf == "†" else suf) + "}$"


SHORT_LABEL = {"SUPPORTS": "SUP", "REFUTES": "REF", "NOT ENOUGH INFO": "NEI"}


def paper_table(contrasts: pd.DataFrame, cmh: pd.DataFrame, cid: str) -> pd.DataFrame:
    """Rows = outcome; columns = per dataset: within-label diffs and the pooled MH OR."""
    cols, data = [], {}
    for pretty in DATASETS.values():
        c = contrasts[(contrasts["dataset"] == pretty) & (contrasts["contrast"] == cid)]
        m = cmh[(cmh["dataset"] == pretty) & (cmh["contrast"] == cid)].set_index("outcome")
        labels = [l for l in LABEL_ORDER if l in c["label"].unique()]
        for lab in labels:
            key = f"{pretty} {SHORT_LABEL[lab]}"
            cols.append(key)
            for _, r in c[c["label"] == lab].iterrows():
                data.setdefault(r["outcome"], {})[key] = f"{r['diff_pp']:+.1f}{r['stars']}"
        key = f"{pretty} MH OR"
        cols.append(key)
        for outcome, r in m.iterrows():
            data.setdefault(outcome, {})[key] = (f"{r['mh_or']:.2f} [{r['or_ci_low']:.2f}, {r['or_ci_high']:.2f}]{r['stars']}"
                                                 if not pd.isna(r["mh_or"]) else "")
    order = [name for _, name, _ in OUTCOMES]
    return pd.DataFrame(data).T.reindex(order)[cols].fillna("–")


def main() -> None:
    all_rates, all_contrasts, all_cmh = [], [], []
    for ds, pretty in DATASETS.items():
        df, n_excl = load(ds)
        rates, contrasts, cmh = within_label(df, pretty)
        rates.to_csv(RES / ds / "e3_within_label_rates.csv", index=False)
        contrasts.to_csv(RES / ds / "e3_within_label_contrasts.csv", index=False)
        cmh.to_csv(RES / ds / "e3_cmh.csv", index=False)
        all_rates.append(rates); all_contrasts.append(contrasts); all_cmh.append(cmh)
        print(f"\n===== {pretty} (N = {len(df)}) =====")
        print("-- within-label contrasts (pp)")
        print(contrasts[["label", "outcome", "contrast", "n_a", "rate_a_pct", "n_b", "rate_b_pct", "diff_pp", "ci_low_pp", "ci_high_pp", "p", "stars"]]
              .round(3).to_string(index=False))
        print("-- CMH pooled across labels")
        print(cmh[["outcome", "contrast", "labels_pooled", "mh_or", "or_ci_low", "or_ci_high", "cmh_chi2", "cmh_p", "stars"]].round(4).to_string(index=False))

    rates = pd.concat(all_rates); contrasts = pd.concat(all_contrasts); cmh = pd.concat(all_cmh)
    rates.to_csv(OUT_X / "e3_within_label_rates.csv", index=False)
    contrasts.to_csv(OUT_X / "e3_within_label_contrasts.csv", index=False)
    cmh.to_csv(OUT_X / "e3_cmh.csv", index=False)

    md = ["# Experiment E3: evidence-side effects within each gold label\n",
          "Cells: percentage-point change within the label (mixed − all-support, or all-refute − all-support), "
          "stars from a two-proportion z-test (*** p<0.001, ** p<0.01, * p<0.05, † p<0.1). "
          "MH OR: Mantel–Haenszel odds ratio pooled across labels, Robins–Breslow–Greenland 95% CI, stars from the CMH test.\n"]
    tex = ["% Experiment E3 tables. Generated by scripts/experiment_e3_within_label.py\n"]
    for cid, cname, _, _ in CONTRASTS:
        t = paper_table(contrasts, cmh, cid)
        print(f"\n===== PAPER TABLE: {cname}, within each gold label =====")
        print(t.to_string())
        md.append(f"## {cname}\n\n" + t.to_markdown() + "\n")
        tex.append("\\begin{table}[t]\n\\centering\\small\n"
                   f"\\caption{{{cname}, within each gold label. Percentage-point change in the flag rate; "
                   "MH OR: Mantel--Haenszel odds ratio pooled across labels with 95\\% CI. "
                   "$^{***}p<0.001$, $^{**}p<0.01$, $^{*}p<0.05$, $^{\\dagger}p<0.1$.}\n"
                   f"\\label{{tab:e3-{cid}}}\n\\begin{{tabular}}{{l{'r' * len(t.columns)}}}\n\\toprule\n & "
                   + " & ".join(t.columns) + " \\\\\n\\midrule")
        for outcome, row in t.iterrows():
            tex.append(f"{outcome} & " + " & ".join(tex_num(str(v)) for v in row.values) + " \\\\")
        tex.append("\\bottomrule\n\\end{tabular}\n\\end{table}\n")
    # group sizes per label for the supplement
    sizes = rates[rates["contrast"] == "disagreement"].drop_duplicates(["dataset", "label", "group"])
    sizes = pd.concat([sizes, rates[(rates["contrast"] == "refutation") & (rates["group"] == "all_refute")].drop_duplicates(["dataset", "label", "group"])])
    piv = sizes.pivot_table(index=["dataset", "label"], columns="group", values="n", aggfunc="first")[GROUPS]
    md.append("## Group sizes per label\n\n" + piv.to_markdown() + "\n")
    (OUT_X / "e3_summary.md").write_text("\n".join(md))
    (OUT_X / "e3_summary.tex").write_text("\n".join(tex))
    print("\n===== group sizes per label ====="); print(piv.to_string())
    print(f"\nWrote results/<dataset>/e3_*.csv and {OUT_X}/e3_summary.{{md,tex}}")


if __name__ == "__main__":
    main()
