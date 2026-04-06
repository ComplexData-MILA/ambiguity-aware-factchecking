"""
Evidence contradiction ambiguity.

This module evaluates ambiguity in the evidence available to a fact-checker,
given a claim and a set of retrieved evidence (e.g., from a RAG pipeline).
It does NOT measure end-to-end truth or retrieval quality.

Why it matters:
- Mixed evidence can create contested verification outcomes: different verifiers
  (or the same verifier at different times) may reach different conclusions if
  evidence both supports and contradicts a claim.

"""

from __future__ import annotations

import json
import os
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from enum import Enum
from typing import Any


class RelationLabel(str, Enum):
    SUPPORT = "SUPPORT"
    CONTRADICT = "CONTRADICT"
    UNRELATED = "UNRELATED"


@dataclass(frozen=True)
class LabeledEvidenceItem:
    id: str
    text: str
    label: RelationLabel


@dataclass(frozen=True)
class UnlabeledEvidenceItem:
    id: str
    text: str


def judge_relation(claim: str, evidence_text: str) -> RelationLabel:
    """
    Placeholder stub for a future relation judge.

    In real systems this might be a human annotation process or an LLM-based
    judge that labels each evidence chunk as supporting, contradicting, or
    unrelated to the claim. This repo intentionally avoids external APIs.
    """

    raise NotImplementedError("This repo uses pre-labeled evidence; no judge is implemented.")


def judge_relation_with_ollama(
    *,
    claim: str,
    evidence_text: str,
    ollama_base_url: str | None = None,
    ollama_model: str = "llama3.1:8b",
    timeout_s: float = 60.0,
) -> RelationLabel:
    """
    Label one evidence chunk with a local Ollama model.

    This calls ``POST /api/chat`` on a locally-running Ollama server (no API key).
    The model is instructed to return strict JSON with a single field:

        {"label": "SUPPORT" | "CONTRADICT" | "UNRELATED"}

    If parsing fails, this function raises ``ValueError``.
    """

    base = (ollama_base_url or os.environ.get("OLLAMA_BASE_URL") or "http://localhost:11434").rstrip("/")
    url = f"{base}/api/chat"

    system = (
        "You are a strict fact-checking relation judge.\n"
        "Given a CLAIM and an EVIDENCE chunk, label the evidence as:\n"
        "- SUPPORT: evidence directly supports the claim.\n"
        "- CONTRADICT: evidence directly contradicts the claim.\n"
        "- UNRELATED: evidence is not relevant to verifying the claim.\n"
        "You MUST return ONLY valid JSON with exactly one key: label.\n"
        "Allowed labels: SUPPORT, CONTRADICT, UNRELATED.\n"
        "No extra keys. No markdown. No code fences. No explanations.\n"
        "Examples (follow EXACTLY):\n"
        '{"label":"SUPPORT"}\n'
        '{"label":"CONTRADICT"}\n'
        '{"label":"UNRELATED"}'
    )

    user = (
        f"CLAIM:\n{claim}\n\n"
        f"EVIDENCE:\n{evidence_text}\n\n"
        "Return only JSON with the single key label."
    )

    payload = {
        "model": ollama_model,
        "stream": False,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        "options": {"temperature": 0},
    }

    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
    except urllib.error.URLError as e:
        raise ConnectionError(f"Failed to reach Ollama at {url}: {e}") from e

    try:
        outer = json.loads(raw)
        content = outer["message"]["content"]
    except Exception as e:  # noqa: BLE001 - keep failures readable at call sites
        raise ValueError(f"Unexpected Ollama response shape: {raw[:500]}") from e

    # Parse the model response. Prefer strict JSON, but fall back to extracting a label token
    # when the model returns malformed JSON like {"UNRELATED"}.
    try:
        inner = json.loads(content)
        label_str = str(inner["label"]).strip().upper()
        return RelationLabel(label_str)
    except Exception:
        m = re.search(r"\b(SUPPORT|CONTRADICT|UNRELATED)\b", content.upper())
        if m:
            return RelationLabel(m.group(1))
        raise ValueError(f"Ollama did not return a usable label. Got: {content!r}")


def label_evidence_with_ollama(
    *,
    claim: str,
    evidence: list[UnlabeledEvidenceItem],
    ollama_base_url: str | None = None,
    ollama_model: str = "llama3.1:8b",
    timeout_s: float = 60.0,
    sleep_s: float = 0.0,
) -> list[LabeledEvidenceItem]:
    """
    Label each evidence chunk (SUPPORT/CONTRADICT/UNRELATED) using Ollama.

    `sleep_s` can be used to throttle requests (e.g. 0.1).
    """

    out: list[LabeledEvidenceItem] = []
    for item in evidence:
        label = judge_relation_with_ollama(
            claim=claim,
            evidence_text=item.text,
            ollama_base_url=ollama_base_url,
            ollama_model=ollama_model,
            timeout_s=timeout_s,
        )
        out.append(LabeledEvidenceItem(id=item.id, text=item.text, label=label))
        if sleep_s > 0:
            time.sleep(sleep_s)
    return out


def compute_evidence_contradiction_with_ollama(
    *,
    claim: str,
    evidence: list[UnlabeledEvidenceItem],
    ollama_base_url: str | None = None,
    ollama_model: str = "llama3.1:8b",
    timeout_s: float = 60.0,
    sleep_s: float = 0.0,
) -> dict[str, Any]:
    """
    Convenience wrapper: label evidence with Ollama, then compute contradiction metrics.
    """

    labeled = label_evidence_with_ollama(
        claim=claim,
        evidence=evidence,
        ollama_base_url=ollama_base_url,
        ollama_model=ollama_model,
        timeout_s=timeout_s,
        sleep_s=sleep_s,
    )
    result = compute_evidence_contradiction(claim, labeled)
    result["labeled_evidence"] = [{"id": e.id, "label": e.label.value, "text": e.text} for e in labeled]
    result["judge_metadata"] = {"judge": "ollama", "model": ollama_model, "base_url": ollama_base_url}
    return result


def compute_pairwise_conflict_ratio(evidence: list[LabeledEvidenceItem]) -> float | None:
    """
    Pairwise conflict ratio over *relevant* evidence items.

    - Relevant items are SUPPORT or CONTRADICT.
    - A SUPPORT-vs-CONTRADICT pair counts as a conflicting pair.
    - SUPPORT-SUPPORT and CONTRADICT-CONTRADICT are non-conflicting relevant pairs.

    Returns None if fewer than 2 relevant items exist.
    """

    relevant = [e for e in evidence if e.label in (RelationLabel.SUPPORT, RelationLabel.CONTRADICT)]
    n = len(relevant)
    if n < 2:
        return None

    total_pairs = n * (n - 1) // 2
    conflicting = 0
    for i in range(n):
        for j in range(i + 1, n):
            li = relevant[i].label
            lj = relevant[j].label
            if (li == RelationLabel.SUPPORT and lj == RelationLabel.CONTRADICT) or (
                li == RelationLabel.CONTRADICT and lj == RelationLabel.SUPPORT
            ):
                conflicting += 1

    return conflicting / total_pairs


def _ambiguity_level_from_ec(ec: float | None) -> str:
    if ec is None:
        return "unknown"
    if ec < 0.2:
        return "low"
    if ec < 0.5:
        return "medium"
    return "high"


def compute_evidence_contradiction(claim: str, evidence: list[LabeledEvidenceItem]) -> dict:
    """
    Compute evidence contradiction ambiguity for a claim.

    Main metric: Evidence Contradiction (EC)
      EC = contradict_count / (support_count + contradict_count)

    EC is None if there are no relevant items (support+contradict == 0).
    """

    support_count = sum(1 for e in evidence if e.label == RelationLabel.SUPPORT)
    contradict_count = sum(1 for e in evidence if e.label == RelationLabel.CONTRADICT)
    unrelated_count = sum(1 for e in evidence if e.label == RelationLabel.UNRELATED)
    relevant_count = support_count + contradict_count

    if relevant_count == 0:
        ec: float | None = None
        ec_explanation = "No relevant evidence (support + contradict == 0); EC is undefined."
    else:
        ec = contradict_count / relevant_count
        ec_explanation = None

    pairwise = compute_pairwise_conflict_ratio(evidence)

    return {
        "claim": claim,
        "support_count": support_count,
        "contradict_count": contradict_count,
        "unrelated_count": unrelated_count,
        "relevant_count": relevant_count,
        "evidence_contradiction_score": ec,
        "evidence_contradiction_explanation": ec_explanation,
        "pairwise_conflict_ratio": pairwise,
        "ambiguity_level": _ambiguity_level_from_ec(ec),
    }


if __name__ == "__main__":
    # Ollama-only demo (llama3 relation judge).
    # Requires a running Ollama server at http://localhost:11434.

    toy_cases: list[tuple[str, str, list[UnlabeledEvidenceItem]]] = [
        (
            "all_support",
            "Paris is the capital of France.",
            [
                UnlabeledEvidenceItem("e1", "Paris is the capital and most populous city of France."),
                UnlabeledEvidenceItem("e2", "France's capital city is Paris."),
            ],
        ),
        (
            "mixed_support_contradict",
            "The city of X has banned cars downtown.",
            [
                UnlabeledEvidenceItem("e1", "City council passed a car ban ordinance for the downtown area."),
                UnlabeledEvidenceItem("e2", "Local paper reports the car ban was repealed last month."),
                UnlabeledEvidenceItem("e3", "Tourist guide describes downtown attractions."),
            ],
        ),
        (
            "no_relevant",
            "Mount Everest is in Italy.",
            [
                UnlabeledEvidenceItem("e1", "Pasta is a staple food of Italian cuisine."),
                UnlabeledEvidenceItem("e2", "Italy is a country in Southern Europe."),
            ],
        ),
    ]

    for name, claim, ev in toy_cases:
        print("=" * 80)
        print(f"Ollama toy case: {name}")
        print(f"CLAIM: {claim}")
        try:
            out = compute_evidence_contradiction_with_ollama(
                claim=claim,
                evidence=ev,
                ollama_model=os.environ.get("OLLAMA_MODEL", "llama3.1:8b"),
                ollama_base_url=os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434"),
            )
            print(out)
        except Exception as e:  
            print("Ollama judge demo failed (is Ollama running?).")
            print(f"Error: {e}")
