"""
Evidence gaps / missingness ambiguity.

This module evaluates ambiguity in the evidence available to a fact-checker.
It is a proxy for evidence coverage, not a measure of truth.

Why it matters:
- When evidence is missing or very thin, a model or verifier is forced to guess
  or hedge, leading to low-confidence outcomes.
"""

from __future__ import annotations

from typing import Any


def compute_evidence_gap(num_items: int) -> dict:
    """
    Bucket evidence missingness using the required rubric:

    - 0 items: critical
    - 1–2 items: high
    - 3–4 items: medium
    - 5+ items: low
    """

    n = int(num_items)
    if n < 0:
        n = 0

    if n == 0:
        return {
            "num_items": n,
            "gap_category": "critical",
            "description": "No evidence collected; the model is basically forced to guess.",
            "needs_guessing": True,
        }
    if n <= 2:
        return {
            "num_items": n,
            "gap_category": "high",
            "description": "Very thin evidence; likely incomplete or biased view.",
            "needs_guessing": True,
        }
    if n <= 4:
        return {
            "num_items": n,
            "gap_category": "medium",
            "description": "Some backing, but not very robust; missing coverage is still possible.",
            "needs_guessing": False,
        }
    return {
        "num_items": n,
        "gap_category": "low",
        "description": "Plenty of evidence; the claim is better supported and the model doesn’t need to guess as much.",
        "needs_guessing": False,
    }


def compute_evidence_gap_from_items(evidence: list[Any]) -> dict:
    """Convenience wrapper around :func:`compute_evidence_gap`."""

    return compute_evidence_gap(len(evidence))


if __name__ == "__main__":
    for n in (0, 2, 4, 5):
        print(compute_evidence_gap(n))
