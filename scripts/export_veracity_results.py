"""
Export Veracity data in the required format:

claim_id,claim_text,veracity_score,analysis_text,evidence

The evidence field is a JSON object exactly in this shape:
{
  "https://source-url": "retrieved snippet",
  "https://another-source-url": "retrieved snippet"
}

Usage:
python export_veracity_results.py --results-dir veracity_covidfact_results
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def choose_analysis(rows: list[dict[str, str]]) -> dict[str, str] | None:
    """Prefer an analysis with a completed written explanation."""
    if not rows:
        return None
    finished = [r for r in rows if (r.get("analysis_text") or "").strip()]
    candidates = finished or rows
    return max(candidates, key=lambda row: row.get("created_at_api") or "")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--results-dir",
        default="veracity_covidfact_results",
        help="Folder containing dataset_claims.csv, analyses.csv, and sources.csv.",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Optional output path. Default: <results-dir>/veracity_results.csv",
    )
    args = parser.parse_args()

    root = Path(args.results_dir)
    claims = read_csv(root / "dataset_claims.csv")
    analyses = read_csv(root / "analyses.csv")
    sources = read_csv(root / "sources.csv")

    analyses_by_dataset: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in analyses:
        analyses_by_dataset[row["dataset_id"]].append(row)

    sources_by_analysis: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in sources:
        sources_by_analysis[row["api_analysis_id"]].append(row)

    result_rows = []
    for claim in claims:
        claim_id = (claim.get("api_claim_id") or "").strip()
        if not claim_id:
            continue

        analysis = choose_analysis(analyses_by_dataset.get(claim["dataset_id"], []))

        # Exact requested evidence structure: URL -> snippet.
        evidence: dict[str, str] = {}
        if analysis:
            for source in sources_by_analysis.get(analysis["api_analysis_id"], []):
                url = (source.get("url") or "").strip()
                snippet = (source.get("snippet") or "").strip()
                if url and url not in evidence:
                    evidence[url] = snippet

        result_rows.append({
            "claim_id": claim_id,
            "claim_text": claim.get("claim_text") or "",
            "veracity_score": analysis.get("veracity_score", "") if analysis else "",
            "analysis_text": analysis.get("analysis_text", "") if analysis else "",
            "evidence": json.dumps(evidence, ensure_ascii=False),
        })

    output = Path(args.output) if args.output else root / "veracity_results.csv"
    with output.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "claim_id",
                "claim_text",
                "veracity_score",
                "analysis_text",
                "evidence",
            ],
        )
        writer.writeheader()
        writer.writerows(result_rows)

    print(f"Saved {len(result_rows)} rows to {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
