"""
Evidence timeliness / freshness ambiguity.

This module does NOT evaluate a RAG system end-to-end. It evaluates the evidence
available to a fact-checker for a given claim/question. Stale evidence can make
an otherwise-correct verifier look wrong on time-sensitive questions.

Metric
------
- Base: freshness_gap_days = reference_date - evidence_date
- Default: evidence is "stale" if freshness_gap_days > 365

Temporal specificity matters:
- For "current" questions, reference_date should be the query_date.
- For explicitly historical questions (e.g., "What happened in 2016?"), callers
  should set reference_date to the relevant historical date so that evidence
  from that period is not incorrectly flagged as stale.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from statistics import mean


@dataclass(frozen=True)
class EvidenceItem:
    """A single retrieved evidence chunk with a known publication/last-updated date."""

    id: str
    text: str
    evidence_date: date


@dataclass(frozen=True)
class TimelinessInput:
    """
    Input for evidence timeliness scoring.

    - reference_date: optional override for historically-scoped questions.
    """

    claim: str
    query_date: date
    evidence: list[EvidenceItem]
    reference_date: date | None = None
    stale_threshold_days: int = 365


def _ambiguity_level_from_stale_fraction(stale_fraction: float) -> str:
    if stale_fraction <= 0.0:
        return "low"
    if stale_fraction < 0.5:
        return "medium"
    return "high"


def compute_evidence_timeliness(input_data: TimelinessInput) -> dict:
    """
    Compute evidence timeliness / staleness ambiguity.

    Returns a plain dict for easy logging/serialization.
    """

    reference_date = input_data.reference_date or input_data.query_date
    threshold_days = int(input_data.stale_threshold_days)
    if threshold_days < 0:
        threshold_days = 0

    per_item_gap_days: dict[str, int] = {}
    stale_items: list[str] = []

    for item in input_data.evidence:
        gap = (reference_date - item.evidence_date).days
        per_item_gap_days[item.id] = gap
        if gap > threshold_days:
            stale_items.append(item.id)

    n = len(input_data.evidence)
    stale_fraction = 0.0 if n == 0 else (len(stale_items) / n)
    mean_gap_days = 0.0 if n == 0 else float(mean(per_item_gap_days.values()))

    return {
        "reference_date": reference_date.isoformat(),
        "threshold_days": threshold_days,
        "per_item_gap_days": per_item_gap_days,
        "stale_items": stale_items,
        "stale_fraction": stale_fraction,
        "mean_gap_days": mean_gap_days,
        "ambiguity_level": _ambiguity_level_from_stale_fraction(stale_fraction),
    }


if __name__ == "__main__":
    # Small demo using toy-like values (no external deps).
    demo = TimelinessInput(
        claim="Is Tehran in blackout now?",
        query_date=date(2026, 4, 2),
        evidence=[
            EvidenceItem(id="e1", text="Recent update about power outages.", evidence_date=date(2026, 3, 30)),
            EvidenceItem(id="e2", text="Old article about an unrelated blackout.", evidence_date=date(2020, 1, 1)),
        ],
    )
    print(compute_evidence_timeliness(demo))
