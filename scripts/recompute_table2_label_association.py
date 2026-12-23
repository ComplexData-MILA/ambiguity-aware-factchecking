"""Recompute Table 2: chi-square and Cramer's V between ambiguity strata and gold labels.

The published evidence-axis association in ambiguity_label_association.csv keeps
claims whose evidence_contradiction is missing (evidence_stratum == "unknown").
Section 4.2 of the paper excludes those claims from evidence-axis analyses.
This script reports both versions side by side.

For each dataset it:
  - drops rows with label == "MISSING"
  - builds label x stratum contingency tables (corrected evidence axis drops "unknown")
  - computes N, chi2, dof, p-value (scipy.stats.chi2_contingency, correction=False)
    and Cramer's V
  - writes per-dataset tables, a cross-dataset summary, supplement markdown/LaTeX,
    and the label composition of the unknown evidence group
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency

REPO = Path(__file__).resolve().parents[1]
RES = REPO / "results"
CROSS = RES / "cross_dataset"

DATASETS = [
    ("fever_4000", "FEVER"),
    ("covidfact", "COVIDFact"),
    ("faviq", "FaVIQ"),
]
STRATUM_ORDER = ["low", "mid", "high"]
LABEL_ORDER = ["SUPPORTS", "REFUTES", "NOT ENOUGH INFO"]
ASSOC_COLUMNS = [
    "axis",
    "version",
    "n",
    "n_excluded",
    "pct_excluded",
    "labels",
    "strata",
    "chi2",
    "dof",
    "p_value",
    "cramers_v",
]


def _ordered_labels(values: pd.Series) -> list[str]:
    present = [str(v) for v in values.dropna().unique().tolist()]
    ordered = [lab for lab in LABEL_ORDER if lab in present]
    ordered.extend(sorted(lab for lab in present if lab not in ordered))
    return ordered


def _ordered_strata(values: pd.Series, include_unknown: bool) -> list[str]:
    present = set(str(v) for v in values.dropna().unique().tolist())
    order = list(STRATUM_ORDER)
    if include_unknown:
        order.append("unknown")
    return [s for s in order if s in present]


def contingency_with_totals(
    labels: pd.Series, strata: pd.Series, include_unknown: bool
) -> pd.DataFrame:
    """Label x stratum counts with a Total row and Total column."""
    row_order = _ordered_labels(labels)
    col_order = _ordered_strata(strata, include_unknown=include_unknown)
    ct = pd.crosstab(labels, strata)
    ct = ct.reindex(index=row_order, columns=col_order, fill_value=0).astype(int)
    ct["Total"] = ct.sum(axis=1)
    total = ct.sum(axis=0)
    total.name = "Total"
    ct = pd.concat([ct, total.to_frame().T])
    ct.index.name = "label"
    return ct


def association_stats(ct_counts: pd.DataFrame) -> dict[str, float | int]:
    """Chi-square, dof, p-value, and Cramer's V from a counts table without totals."""
    observed = ct_counts.to_numpy(dtype=float)
    n = int(observed.sum())
    n_rows, n_cols = observed.shape
    if n == 0 or n_rows < 2 or n_cols < 2:
        return {
            "n": n,
            "labels": n_rows,
            "strata": n_cols,
            "chi2": float("nan"),
            "dof": float("nan"),
            "p_value": float("nan"),
            "cramers_v": float("nan"),
        }
    chi2, p_value, dof, _expected = chi2_contingency(observed, correction=False)
    k = min(n_rows - 1, n_cols - 1)
    cramers_v = math.sqrt(chi2 / (n * k)) if k > 0 else float("nan")
    return {
        "n": n,
        "labels": n_rows,
        "strata": n_cols,
        "chi2": float(chi2),
        "dof": int(dof),
        "p_value": float(p_value),
        "cramers_v": float(cramers_v),
    }


def unknown_composition(valid: pd.DataFrame) -> pd.DataFrame:
    unknown = valid[valid["evidence_stratum"] == "unknown"]
    n_unknown = len(unknown)
    rows = []
    for label in _ordered_labels(valid["label"]):
        n = int((unknown["label"] == label).sum())
        pct = (100.0 * n / n_unknown) if n_unknown else float("nan")
        rows.append({"label": label, "n": n, "pct": pct})
    rows.append({"label": "Total", "n": n_unknown, "pct": 100.0 if n_unknown else float("nan")})
    return pd.DataFrame(rows)


def df_to_md(df: pd.DataFrame, digits: int = 3) -> str:
    def cell(v: object) -> str:
        if isinstance(v, (float, np.floating)):
            if math.isnan(float(v)):
                return "n/a"
            return f"{float(v):.{digits}f}"
        if isinstance(v, (int, np.integer)):
            return str(int(v))
        return str(v)

    show = df.reset_index() if df.index.name else df
    cols = [str(c) for c in show.columns]
    header = "| " + " | ".join(cols) + " |"
    sep = "| " + " | ".join("---" for _ in cols) + " |"
    body = [
        "| " + " | ".join(cell(v) for v in row) + " |"
        for row in show.itertuples(index=False, name=None)
    ]
    return "\n".join([header, sep] + body)


def df_to_tex(df: pd.DataFrame, digits: int = 3) -> str:
    def cell(v: object) -> str:
        if isinstance(v, (float, np.floating)):
            if math.isnan(float(v)):
                return "n/a"
            return f"{float(v):.{digits}f}"
        if isinstance(v, (int, np.integer)):
            return str(int(v))
        text = str(v).replace("_", r"\_").replace("%", r"\%")
        return text

    show = df.reset_index() if df.index.name else df
    cols = [str(c).replace("_", r"\_") for c in show.columns]
    align = "l" + "r" * (len(cols) - 1)
    lines = [
        r"\begin{tabular}{" + align + "}",
        r"\toprule",
        " & ".join(cols) + r" \\",
        r"\midrule",
    ]
    for row in show.itertuples(index=False, name=None):
        lines.append(" & ".join(cell(v) for v in row) + r" \\")
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    return "\n".join(lines)


def process_dataset(ds: str, display: str) -> dict[str, object]:
    path = RES / ds / "merged_per_claim.csv"
    df = pd.read_csv(path)
    valid = df[df["label"] != "MISSING"].copy()
    n_valid = len(valid)
    unknown_mask = valid["evidence_stratum"] == "unknown"
    n_excluded = int(unknown_mask.sum())
    pct_excluded = (100.0 * n_excluded / n_valid) if n_valid else float("nan")

    evidence_corrected = valid.loc[~unknown_mask]
    tables = {
        "claim_corrected": contingency_with_totals(
            valid["label"], valid["claim_stratum"], include_unknown=False
        ),
        "claim_published": contingency_with_totals(
            valid["label"], valid["claim_stratum"], include_unknown=False
        ),
        "evidence_corrected": contingency_with_totals(
            evidence_corrected["label"],
            evidence_corrected["evidence_stratum"],
            include_unknown=False,
        ),
        "evidence_published": contingency_with_totals(
            valid["label"], valid["evidence_stratum"], include_unknown=True
        ),
    }

    assoc_rows: list[dict[str, object]] = []
    for axis, version, table, excluded, pct in [
        ("claim", "published", tables["claim_published"], 0, 0.0),
        ("claim", "corrected", tables["claim_corrected"], 0, 0.0),
        ("evidence", "published", tables["evidence_published"], 0, 0.0),
        ("evidence", "corrected", tables["evidence_corrected"], n_excluded, pct_excluded),
    ]:
        counts = table.drop(index="Total").drop(columns="Total")
        stats = association_stats(counts)
        assoc_rows.append(
            {
                "axis": axis,
                "version": version,
                "n": stats["n"],
                "n_excluded": excluded,
                "pct_excluded": pct,
                "labels": stats["labels"],
                "strata": stats["strata"],
                "chi2": stats["chi2"],
                "dof": stats["dof"],
                "p_value": stats["p_value"],
                "cramers_v": stats["cramers_v"],
            }
        )
    association = pd.DataFrame(assoc_rows)[ASSOC_COLUMNS]
    unknown = unknown_composition(valid)
    unknown.insert(0, "dataset", display)

    out_dir = RES / ds
    tables["evidence_corrected"].to_csv(out_dir / "table2_contingency_evidence.csv")
    tables["claim_corrected"].to_csv(out_dir / "table2_contingency_claim.csv")
    association.to_csv(out_dir / "ambiguity_label_association_corrected.csv", index=False)

    return {
        "dataset": ds,
        "display": display,
        "n_valid": n_valid,
        "n_excluded": n_excluded,
        "pct_excluded": pct_excluded,
        "tables": tables,
        "association": association,
        "unknown": unknown,
    }


def write_supplement(results: list[dict[str, object]], summary: pd.DataFrame) -> None:
    md: list[str] = [
        "# Table 2 supplement: ambiguity strata versus gold labels",
        "",
        "Corrected evidence-axis tables exclude claims with `evidence_stratum == \"unknown\"`",
        "(missing `evidence_contradiction`). Claim-axis tables keep all labeled claims.",
        "Chi-square tests use `scipy.stats.chi2_contingency(..., correction=False)`.",
        "Cramer's V = sqrt(chi2 / (N * min(rows-1, cols-1))).",
        "",
        "## Summary (published vs corrected)",
        "",
        df_to_md(summary, digits=4),
        "",
    ]
    tex: list[str] = [
        r"% Table 2 supplement: ambiguity strata versus gold labels",
        r"% Corrected evidence-axis tables exclude unknown (missing evidence_contradiction).",
        r"\section*{Table 2 supplement: ambiguity strata versus gold labels}",
        r"Corrected evidence-axis tables exclude claims with unknown evidence stratum.",
        r"Chi-square tests use \texttt{scipy.stats.chi2\_contingency} with \texttt{correction=False}.",
        r"Cramer's $V = \sqrt{\chi^2 / (N \cdot \min(r-1, c-1))}$.",
        "",
        r"\subsection*{Summary (published vs corrected)}",
        df_to_tex(summary, digits=4),
        "",
    ]

    for item in results:
        display = str(item["display"])
        tables = item["tables"]  # type: ignore[assignment]
        md.extend(
            [
                f"## {display}",
                "",
                f"Labeled claims: {item['n_valid']}. "
                f"Evidence-axis exclusions (unknown): {item['n_excluded']} "
                f"({item['pct_excluded']:.1f}%).",
                "",
                "### Claim axis (corrected)",
                "",
                df_to_md(tables["claim_corrected"], digits=0),
                "",
                "### Evidence axis (corrected)",
                "",
                df_to_md(tables["evidence_corrected"], digits=0),
                "",
                "### Unknown evidence group by gold label",
                "",
                df_to_md(item["unknown"].drop(columns=["dataset"]), digits=1),
                "",
            ]
        )
        tex.extend(
            [
                rf"\subsection*{{{display}}}",
                rf"Labeled claims: {item['n_valid']}. "
                rf"Evidence-axis exclusions (unknown): {item['n_excluded']} "
                rf"({item['pct_excluded']:.1f}\%).",
                "",
                r"\paragraph{Claim axis (corrected)}",
                df_to_tex(tables["claim_corrected"], digits=0),
                "",
                r"\paragraph{Evidence axis (corrected)}",
                df_to_tex(tables["evidence_corrected"], digits=0),
                "",
                r"\paragraph{Unknown evidence group by gold label}",
                df_to_tex(item["unknown"].drop(columns=["dataset"]), digits=1),
                "",
            ]
        )

    CROSS.mkdir(parents=True, exist_ok=True)
    (CROSS / "table2_supplement.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    (CROSS / "table2_supplement.tex").write_text("\n".join(tex) + "\n", encoding="utf-8")


def main() -> None:
    CROSS.mkdir(parents=True, exist_ok=True)
    results = [process_dataset(ds, display) for ds, display in DATASETS]

    summary_rows = []
    unknown_frames = []
    for item in results:
        assoc = item["association"].copy()
        assoc.insert(0, "dataset", item["display"])
        summary_rows.append(assoc)
        unknown_frames.append(item["unknown"])
        print(f"\n===== {item['display']} ({item['dataset']}) =====")
        print(
            f"Labeled claims: {item['n_valid']}; "
            f"unknown evidence: {item['n_excluded']} ({item['pct_excluded']:.1f}%)"
        )
        print("\n-- claim contingency (corrected) --")
        print(item["tables"]["claim_corrected"].to_string())
        print("\n-- evidence contingency (corrected) --")
        print(item["tables"]["evidence_corrected"].to_string())
        print("\n-- evidence contingency (published, unknown kept) --")
        print(item["tables"]["evidence_published"].to_string())
        print("\n-- association (published | corrected) --")
        print(item["association"].to_string(index=False))
        print("\n-- unknown group by label --")
        print(item["unknown"].to_string(index=False))

    summary = pd.concat(summary_rows, ignore_index=True)
    unknown_all = pd.concat(unknown_frames, ignore_index=True)
    summary.to_csv(CROSS / "table2_label_association_corrected.csv", index=False)
    unknown_all.to_csv(CROSS / "unknown_group_by_label.csv", index=False)
    write_supplement(results, summary)

    print("\n===== cross-dataset summary =====")
    print(summary.to_string(index=False))
    print("\n===== unknown group by label (all datasets) =====")
    print(unknown_all.to_string(index=False))
    print(f"\nWrote per-dataset tables under results/<dataset>/")
    print(f"Wrote cross-dataset outputs to {CROSS}")


if __name__ == "__main__":
    main()
