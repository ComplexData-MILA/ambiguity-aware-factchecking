#!/usr/bin/env python3
"""Export canonical scores_evidence.csv from a run_veracity_daily output folder.

Expected input directory contents:
- claims.csv
- analyses.csv
- sources.csv

Output columns match validate_factcheck_pipeline.py:
- claim
- claim_text
- dataset_id
- remote_claim_id
- completed_at
- veracity_score
- analysis_text
- evidence
- n_sources
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any


SCORES_EVIDENCE_COLUMNS = [
    "claim",
    "claim_text",
    "dataset_id",
    "remote_claim_id",
    "completed_at",
    "veracity_score",
    "analysis_text",
    "evidence",
    "n_sources",
]


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def analysis_created_at(row: dict[str, str]) -> str:
    raw = row.get("raw_json", "")
    if not raw.strip():
        return ""
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError:
        return ""
    if not isinstance(payload, dict):
        return ""
    value = payload.get("created_at")
    return "" if value is None else str(value)


def choose_analysis(rows: list[dict[str, str]]) -> dict[str, str] | None:
    if not rows:
        return None
    finished = [row for row in rows if (row.get("analysis_text") or "").strip()]
    candidates = finished or rows
    return max(
        candidates,
        key=lambda row: (
            analysis_created_at(row),
            row.get("analysis_index") or "",
            row.get("id") or "",
        ),
    )


def parse_score(row: dict[str, str]) -> str:
    score = (row.get("score") or "").strip()
    if score:
        return score
    raw = row.get("raw_json", "")
    if not raw.strip():
        return ""
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError:
        return ""
    if not isinstance(payload, dict):
        return ""
    value = payload.get("veracity_score")
    return "" if value is None else str(value)


def build_evidence(rows: list[dict[str, str]]) -> dict[str, str]:
    evidence: dict[str, str] = {}
    for row in rows:
        url = (row.get("url") or "").strip()
        snippet = (row.get("snippet") or "").strip()
        if not url:
            continue
        if url not in evidence:
            evidence[url] = snippet
        elif not evidence[url] and snippet:
            evidence[url] = snippet
    return evidence


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--results-dir",
        type=Path,
        required=True,
        help="Folder produced by scripts/run_veracity_daily.py.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional output path. Default: <results-dir>/scores_evidence.csv",
    )
    parser.add_argument(
        "--allow-partial",
        action="store_true",
        help="Export only completed claims instead of failing when the run is incomplete.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    root = args.results_dir
    output = args.output or (root / "scores_evidence.csv")

    claims = read_csv(root / "claims.csv")
    analyses = read_csv(root / "analyses.csv")
    sources = read_csv(root / "sources.csv")

    analyses_by_claim: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in analyses:
        analyses_by_claim[str(row.get("claim_id") or "")].append(row)

    sources_by_analysis: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in sources:
        sources_by_analysis[str(row.get("analysis_id") or "")].append(row)

    output_rows: list[dict[str, str]] = []
    incomplete_claims: list[str] = []

    for claim in claims:
        status = (claim.get("status") or "").strip()
        claim_text = claim.get("claim_text") or ""
        if status != "completed":
            incomplete_claims.append(claim.get("dataset_id") or claim_text)
            if not args.allow_partial:
                continue
            else:
                continue

        analysis = choose_analysis(analyses_by_claim.get(str(claim.get("id") or ""), []))
        if analysis is None:
            if not args.allow_partial:
                raise SystemExit(
                    f"No analysis row found for completed claim {claim.get('dataset_id') or claim_text!r}."
                )
            continue

        evidence = build_evidence(sources_by_analysis.get(str(analysis.get("id") or ""), []))
        output_rows.append(
            {
                "claim": claim_text,
                "claim_text": claim_text,
                "dataset_id": claim.get("dataset_id") or "",
                "remote_claim_id": claim.get("remote_claim_id") or "",
                "completed_at": claim.get("completed_at") or "",
                "veracity_score": parse_score(analysis),
                "analysis_text": analysis.get("analysis_text") or "",
                "evidence": json.dumps(evidence, ensure_ascii=False),
                "n_sources": str(len(evidence)),
            }
        )

    if incomplete_claims and not args.allow_partial:
        preview = ", ".join(str(item) for item in incomplete_claims[:5])
        more = "" if len(incomplete_claims) <= 5 else f" (+{len(incomplete_claims) - 5} more)"
        raise SystemExit(
            f"Run is not complete: found {len(incomplete_claims)} non-completed claim(s): {preview}{more}"
        )

    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=SCORES_EVIDENCE_COLUMNS)
        writer.writeheader()
        writer.writerows(output_rows)

    print(f"Saved {len(output_rows)} rows to {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
