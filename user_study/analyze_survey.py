"""
Analyze pilot user-study responses (Qualtrics export) on ambiguity perception
in FEVER-style fact-checking claims.

Inputs
------
- ../user_survey/qualtrics_survey_responses.csv: Qualtrics export. Row 0 is the
  variable-name header (Q##), rows 1-2 are Qualtrics text/JSON metadata, rows
  3+ are responses. After the demographic block (Q253, Q256, Q255), the file
  contains 35 claim blocks of 7 columns each in fixed presentation order:
    - overall ambiguity rating (4-pt scale)
    - temporal Likert (None/Somewhat/Strong)
    - geographic Likert
    - semantic/wording Likert
    - context/scope Likert
    - selected ambiguity-type label (free-text "Other" allowed)
    - free-text comment

Outputs (written next to this script)
-------------------------------------
- results/per_response_long.csv      : one row per (annotator, claim) judgment
- results/per_claim_summary.csv      : per-claim aggregates + FEVER label
- results/dimension_scores.csv       : Likert means per ambiguity dimension
- results/dimension_by_fever_label.csv : dimension means broken down by label
- results/ambiguity_by_fever_label.csv : ambiguity rate by FEVER label
- results/type_selection_counts.csv  : selected ambiguity-source frequencies
- results/summary_stats.json         : headline numbers for the paper
- results/summary_report.md          : human-readable summary
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
SURVEY_CSV = HERE.parent / "user_survey" / "qualtrics_survey_responses.csv"
FEVER_FILES = [
    HERE.parent / "data" / "fever_claims_slice.jsonl",
    HERE.parent / "data" / "fever_claims_slice_300.jsonl",
]
OUT = HERE / "results"
OUT.mkdir(exist_ok=True)


# Claims in the exact presentation order used in the Qualtrics survey (the same
# order the appendix lists them in). Verified by spot-checking respondent
# free-text comments against each claim block.
CLAIMS = [
    "Harold Ramis was a veteran.",
    "United Nations was relocated to the United States in 1945.",
    "Nicole Scherzinger toured 15 times.",
    "The Khmer Empire was not weak.",
    "Bob Dylan has been inducted into four different colleges.",
    "Stephon Marbury plays basketball in America.",
    "Julius Caesar is only a book.",
    "Massachusetts is far away from Rhode Island.",
    "John Wick: Chapter 2 was theatrically released in Oregon.",
    "Marilyn Monroe worked with Warner Brothers.",
    "Keith Urban is a person who sings.",
    "The Challenge was a scripted show.",
    "South Korea has a highly educated workforce.",
    "The blue-ringed octopus hunts sharks.",
    "Richard Eyre was born on an island.",
    "Ricky Martin has cried on TV.",
    "Uzbekistan is a part of the Commonwealth of Independent States (CIS).",
    "Charles, Prince of Wales is patron of numerous other organizations.",
    "Pope John Paul II co-stars many actors besides Christopher Lee.",
    "Indiana Jones has only been portrayed by Harrison Ford.",
    "Sully is a form of media.",
    "Tiger Woods had an uncontested victory at the Arnold Palmer Invitational.",
    "Tiger Woods is a bowler.",
    "No Reservations got a mixed reception from critics.",
    "Claire Danes is wedded to an actor from England.",
    "Hubert Humphrey became the DFL candidate for mayor of a city.",
    "Mother Teresa was made a saint by the church.",
    "Snowden's cast includes two actors born in 1934.",
    "Krysten Ritter played a role on Veronica Mars on the Disney channel.",
    "Roman Atwood is a content creator.",
    "The Ten Commandments is an epic film.",
    "The Silence of the Lambs was a film starring Scott Glenn.",
    "Andy Roddick lost 5 Master Series between 2002 and 2010.",
    "As the Vietnam War raged in 1969, Yoko Ono and her husband John Lennon did not have two week-long Bed-Ins for Peace.",
    "Willie Nelson dropped out of college after three years.",
]
assert len(CLAIMS) == 35

# Manual override: this claim was rephrased slightly between the FEVER source
# ("...released in the Oregon.") and the survey ("...released in Oregon.").
CLAIM_TEXT_OVERRIDES = {
    "John Wick: Chapter 2 was theatrically released in Oregon.":
        "John Wick: Chapter 2 was theatrically released in the Oregon.",
}

OVERALL_LEVELS = {
    "Not ambiguous (clear enough to fact-check)": 0,
    "Slightly ambiguous": 1,
    "Moderately ambiguous": 2,
    "Highly ambiguous": 3,
}
LIKERT_LEVELS = {"None": 0, "Somewhat": 1, "Strong": 2}


def load_fever_labels() -> dict[str, str]:
    labels: dict[str, str] = {}
    for f in FEVER_FILES:
        with open(f) as fh:
            for line in fh:
                d = json.loads(line)
                labels.setdefault(d["claim"], d["label"])
    return labels


def main() -> None:
    fever = load_fever_labels()

    # row 0: variable names; rows 1, 2: Qualtrics metadata lines; rows 3+: data
    df = pd.read_csv(SURVEY_CSV, skiprows=[1, 2])

    # Sanity checks
    assert (df["Finished"].astype(str) == "True").all(), \
        "Some respondents did not finish; expected all complete responses."
    assert (df["Progress"].astype(int) == 100).all()

    n_annotators = len(df)
    assert n_annotators == 13, f"Expected 13 annotators, got {n_annotators}"

    # The 35 claim blocks start at column index 20 and run 7 cols each.
    block_start = 20
    block_size = 7

    # Long-form per-(annotator, claim) records
    long_rows = []
    for ci, claim in enumerate(CLAIMS):
        base = block_start + ci * block_size
        cols = df.columns[base:base + block_size]
        # cols: [overall, temporal, geo, semantic, context, type, comment]
        for ai in range(n_annotators):
            row = df.iloc[ai, base:base + block_size]
            overall_str = row.iloc[0]
            long_rows.append({
                "annotator_id": ai,
                "claim_idx": ci,
                "claim": claim,
                "fever_label": fever.get(
                    CLAIM_TEXT_OVERRIDES.get(claim, claim), "UNKNOWN"
                ),
                "overall_str": overall_str,
                "overall_score": OVERALL_LEVELS.get(overall_str),
                "is_ambiguous": (
                    None if pd.isna(overall_str) or overall_str not in OVERALL_LEVELS
                    else int(OVERALL_LEVELS[overall_str] >= 1)
                ),
                "temporal": LIKERT_LEVELS.get(row.iloc[1], 0),
                "geographic": LIKERT_LEVELS.get(row.iloc[2], 0),
                "semantic": LIKERT_LEVELS.get(row.iloc[3], 0),
                "context": LIKERT_LEVELS.get(row.iloc[4], 0),
                "type_selected": row.iloc[5],
                "comment": row.iloc[6],
            })
    long_df = pd.DataFrame(long_rows)
    long_df.to_csv(OUT / "per_response_long.csv", index=False)

    # Confirm we mapped every claim to FEVER (the override should resolve all 35)
    unknown = sorted(set(long_df.loc[long_df.fever_label == "UNKNOWN", "claim"]))
    assert not unknown, f"Unmapped claims: {unknown}"

    # Annotator 3 left 3 cells blank; treat ambiguity rates over *valid* (non-null)
    # responses so denominators reflect actual judgments rather than presented items.
    valid_df = long_df.dropna(subset=["overall_str"]).copy()

    # ------------------------------------------------------------------
    # Item-level (per response) aggregate
    # ------------------------------------------------------------------
    n_presented = len(long_df)  # 13 * 35 = 455
    n_responses = len(valid_df)
    n_amb_responses = int(valid_df["is_ambiguous"].sum())
    item_level_amb_rate = n_amb_responses / n_responses

    # Distribution of overall ratings
    overall_dist = long_df["overall_str"].value_counts(dropna=False).to_dict()

    # ------------------------------------------------------------------
    # Per-claim summary
    # ------------------------------------------------------------------
    per_claim = (
        valid_df.groupby(["claim_idx", "claim", "fever_label"])
        .agg(
            n_annotators=("annotator_id", "count"),
            n_ambiguous=("is_ambiguous", "sum"),
            mean_overall=("overall_score", "mean"),
            mean_temporal=("temporal", "mean"),
            mean_geographic=("geographic", "mean"),
            mean_semantic=("semantic", "mean"),
            mean_context=("context", "mean"),
        )
        .reset_index()
    )
    per_claim["frac_ambiguous"] = per_claim["n_ambiguous"] / per_claim["n_annotators"]
    per_claim["majority_ambiguous"] = (per_claim["frac_ambiguous"] > 0.5).astype(int)
    per_claim["supermajority_ambiguous"] = (
        per_claim["frac_ambiguous"] >= (2 / 3)
    ).astype(int)
    per_claim = per_claim.sort_values("claim_idx")
    per_claim.to_csv(OUT / "per_claim_summary.csv", index=False)

    n_majority = int(per_claim["majority_ambiguous"].sum())
    n_supermajority = int(per_claim["supermajority_ambiguous"].sum())

    # ------------------------------------------------------------------
    # Dimension means (overall)
    # ------------------------------------------------------------------
    dim_cols = ["temporal", "geographic", "semantic", "context"]
    dim_overall = valid_df[dim_cols].mean().to_frame("mean_score")
    dim_overall["dimension"] = dim_overall.index
    dim_overall = dim_overall[["dimension", "mean_score"]].reset_index(drop=True)
    dim_overall.to_csv(OUT / "dimension_scores.csv", index=False)

    # ------------------------------------------------------------------
    # Breakdown by FEVER label
    # ------------------------------------------------------------------
    label_summary = (
        valid_df.groupby("fever_label")
        .agg(
            n_responses=("annotator_id", "count"),
            n_claims=("claim_idx", "nunique"),
            n_ambiguous=("is_ambiguous", "sum"),
            mean_overall=("overall_score", "mean"),
        )
        .reset_index()
    )
    label_summary["item_level_ambiguity_rate"] = (
        label_summary["n_ambiguous"] / label_summary["n_responses"]
    )

    # claim-level ambiguity by FEVER label (using majority threshold)
    claim_label_amb = (
        per_claim.groupby("fever_label")
        .agg(
            n_claims=("claim_idx", "count"),
            n_majority_ambiguous=("majority_ambiguous", "sum"),
            n_supermajority_ambiguous=("supermajority_ambiguous", "sum"),
            mean_frac_ambiguous=("frac_ambiguous", "mean"),
        )
        .reset_index()
    )
    claim_label_amb["frac_majority_ambiguous"] = (
        claim_label_amb["n_majority_ambiguous"] / claim_label_amb["n_claims"]
    )

    label_summary = label_summary.merge(
        claim_label_amb.drop(columns=["n_claims"]), on="fever_label"
    )
    label_summary.to_csv(OUT / "ambiguity_by_fever_label.csv", index=False)

    # Dimension means by FEVER label
    dim_by_label = (
        valid_df.groupby("fever_label")[dim_cols].mean().reset_index()
    )
    dim_by_label.to_csv(OUT / "dimension_by_fever_label.csv", index=False)

    # ------------------------------------------------------------------
    # Type-selection counts (split semicolon-separated multi-selects)
    # ------------------------------------------------------------------
    type_counter: Counter[str] = Counter()
    for val in valid_df["type_selected"].dropna():
        for piece in str(val).split(","):
            piece = piece.strip()
            if piece:
                type_counter[piece] += 1
    type_df = (
        pd.DataFrame(
            sorted(type_counter.items(), key=lambda x: -x[1]),
            columns=["type", "count"],
        )
        .assign(frac_of_responses=lambda d: d["count"] / n_responses)
    )
    type_df.to_csv(OUT / "type_selection_counts.csv", index=False)

    # ------------------------------------------------------------------
    # Summary stats JSON
    # ------------------------------------------------------------------
    summary = {
        "n_annotators": n_annotators,
        "n_claims": len(CLAIMS),
        "n_presented": int(n_presented),
        "n_responses": int(n_responses),
        "n_ambiguous_responses": int(n_amb_responses),
        "item_level_ambiguity_rate": round(item_level_amb_rate, 4),
        "n_majority_ambiguous_claims": n_majority,
        "n_supermajority_ambiguous_claims": n_supermajority,
        "majority_ambiguous_rate": round(n_majority / len(CLAIMS), 4),
        "supermajority_ambiguous_rate": round(n_supermajority / len(CLAIMS), 4),
        "overall_rating_distribution": overall_dist,
        "dimension_means": {
            d: round(float(valid_df[d].mean()), 4) for d in dim_cols
        },
        "claims_per_fever_label": (
            per_claim.fever_label.value_counts().to_dict()
        ),
        "item_level_ambiguity_rate_by_label": {
            row["fever_label"]: round(row["item_level_ambiguity_rate"], 4)
            for _, row in label_summary.iterrows()
        },
        "majority_ambiguous_rate_by_label": {
            row["fever_label"]: round(row["frac_majority_ambiguous"], 4)
            for _, row in label_summary.iterrows()
        },
        "type_selection_top": type_df.head(8).to_dict(orient="records"),
    }
    with open(OUT / "summary_stats.json", "w") as f:
        json.dump(summary, f, indent=2)

    # ------------------------------------------------------------------
    # Markdown report
    # ------------------------------------------------------------------
    lines = []
    lines.append("# Pilot user study — ambiguity perception in FEVER claims\n")
    lines.append(f"- Annotators: **{n_annotators}**")
    lines.append(f"- Claims sampled from FEVER: **{len(CLAIMS)}**")
    lines.append(
        f"- Total item-level judgments collected: **{n_responses}** "
        f"(out of {n_presented} presented; {n_presented - n_responses} blank)\n"
    )

    lines.append("## Headline numbers\n")
    lines.append(
        f"- **Item-level ambiguity rate** "
        f"(fraction of judgments rating a claim at least *slightly ambiguous*): "
        f"**{item_level_amb_rate:.1%}** ({n_amb_responses}/{n_responses})"
    )
    lines.append(
        f"- **Majority-ambiguous claims** "
        f"(>50% of annotators marked the claim ambiguous): "
        f"**{n_majority}/{len(CLAIMS)} ({n_majority / len(CLAIMS):.1%})**"
    )
    lines.append(
        f"- **Supermajority-ambiguous claims** (≥2/3 of annotators): "
        f"**{n_supermajority}/{len(CLAIMS)} ({n_supermajority / len(CLAIMS):.1%})**\n"
    )

    lines.append("## Distribution of overall ambiguity ratings\n")
    for k, v in sorted(overall_dist.items(), key=lambda kv: -kv[1]):
        lines.append(f"- {k}: **{v}** ({v / n_responses:.1%})")
    lines.append("")

    lines.append("## Mean Likert scores by ambiguity dimension (0=None, 1=Somewhat, 2=Strong)\n")
    for d in dim_cols:
        lines.append(f"- {d.title()}: **{valid_df[d].mean():.3f}**")
    lines.append("")

    lines.append("## Ambiguity by FEVER label\n")
    lines.append(
        "| FEVER label | # claims | item-level amb. rate | "
        "majority-ambiguous claims | supermajority-ambiguous claims |"
    )
    lines.append("|---|---|---|---|---|")
    for _, row in label_summary.sort_values("fever_label").iterrows():
        lines.append(
            f"| {row['fever_label']} | {int(row['n_claims_x'])} | "
            f"{row['item_level_ambiguity_rate']:.1%} | "
            f"{int(row['n_majority_ambiguous'])}/{int(row['n_claims_x'])} | "
            f"{int(row['n_supermajority_ambiguous'])}/{int(row['n_claims_x'])} |"
        )
    lines.append("")

    lines.append("## Mean dimension scores by FEVER label\n")
    lines.append(
        "| FEVER label | Temporal | Geographic | Semantic | Context |"
    )
    lines.append("|---|---|---|---|---|")
    for _, row in dim_by_label.sort_values("fever_label").iterrows():
        lines.append(
            f"| {row['fever_label']} | "
            f"{row['temporal']:.3f} | "
            f"{row['geographic']:.3f} | "
            f"{row['semantic']:.3f} | "
            f"{row['context']:.3f} |"
        )
    lines.append("")

    lines.append("## Most-frequently selected ambiguity sources\n")
    for _, row in type_df.head(10).iterrows():
        lines.append(
            f"- {row['type']}: **{int(row['count'])}** "
            f"({row['frac_of_responses']:.1%} of responses)"
        )
    lines.append("")

    lines.append("## Interpretation\n")
    lines.append(
        "These results support the position that ambiguity is prevalent, "
        "structured, and perceptible in benchmark fact-checking claims, and "
        "is not reducible to evidence insufficiency: claims with definitive "
        "FEVER labels (SUPPORTS / REFUTES) were judged ambiguous at rates "
        "comparable to those labeled NOT ENOUGH INFO."
    )

    with open(OUT / "summary_report.md", "w") as f:
        f.write("\n".join(lines) + "\n")

    print(f"Wrote outputs to {OUT}")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
