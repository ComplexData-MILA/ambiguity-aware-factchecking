"""Prompt-sensitivity variants for internal_contradiction (reasoning).

Original judge: ``src/output_layer/reasoning/internal_contradiction.py``
(``judge_internal_contradiction_with_ollama``). Only the judge system prompt
varies; the user payload (FINAL VERDICT LABEL + REASONING) is held constant.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

_SCRIPTS_DIR = Path(__file__).resolve().parent.parent
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

from ollama_common import (  # noqa: E402
    OLLAMA_MODEL,
    OLLAMA_TIMEOUT_S,
    call_with_retries,
    ollama_chat,
    parse_binary_int_key,
)

METRIC_NAME = "internal_contradiction"
AMBIGUITY_TYPE = "reasoning"
RESULT_FIELDS = ["phi_ic"]

# Pruned from 4 to the best-agreeing 3 (Fleiss' kappa=0.740 vs 0.559 for all 4);
# v1 (original pipeline prompt) was the outlier and was dropped. See
# data/prompt_sensitivity/RESULTS.md.
PROMPT_VARIANTS: list[str] = [
    # v1 (was v2): paragraph style.
    (
        "Act as a self-consistency judge for a fact-checking output. You are given the REASONING "
        "text and the FINAL VERDICT LABEL it produced. Set phi_ic to 1 if either the reasoning "
        "contains statements that contradict each other (incompatible claims both presented as "
        "true), or the reasoning does not actually support — or actively conflicts with — the "
        "final verdict label. Set phi_ic to 0 if the reasoning is internally consistent and "
        "supports the verdict. Reply with JSON only, one key phi_ic set to 0 or 1 — no other keys, "
        "no markdown, no explanation.\n"
    ),
    # v2 (was v3): checklist style.
    (
        "Role: self-consistency judge.\n"
        "Given: REASONING, FINAL VERDICT LABEL.\n"
        "Mark phi_ic = 1 if ANY apply:\n"
        "- Reasoning asserts incompatible claims as both true (self-contradiction)\n"
        "- Reasoning does not support, or conflicts with, the final verdict label\n"
        "Otherwise phi_ic = 0.\n"
        'Respond with JSON only: {"phi_ic": 0} or {"phi_ic": 1}. No extra keys, no markdown, no '
        "explanation.\n"
    ),
    # v3 (was v4): question-first style.
    (
        "Question: is there an internal contradiction in the REASONING below, relative to itself "
        "or to the FINAL VERDICT LABEL?\n"
        "Answer phi_ic=1 if the reasoning contains incompatible claims, or if it fails to support "
        "(or conflicts with) the verdict label.\n"
        "Answer phi_ic=0 if the reasoning is self-consistent and supports the verdict.\n"
        'Reply with only: {"phi_ic": 1} or {"phi_ic": 0}.\n'
    ),
]


def run_variant(
    row: dict[str, Any],
    evidence: list[dict[str, str]],
    variant_idx: int,
    *,
    model: str = OLLAMA_MODEL,
    base_url: str | None = None,
    timeout_s: float = OLLAMA_TIMEOUT_S,
    attempts: int = 3,
    retry_sleep_s: float = 2.0,
    cache: dict[str, Any] | None = None,
) -> dict[str, Any]:
    system_prompt = PROMPT_VARIANTS[variant_idx]
    reasoning = str(row.get("analysis_text") or "")
    verdict_label = str(row.get("veracity_score") or "")
    user = f"FINAL VERDICT LABEL:\n{verdict_label}\n\nREASONING:\n{reasoning}\n\nReturn only JSON."

    try:
        content = call_with_retries(
            lambda: ollama_chat(
                system=system_prompt,
                user=user,
                model=model,
                base_url=base_url,
                timeout_s=timeout_s,
            ),
            label="internal_contradiction",
            attempts=attempts,
            retry_sleep_s=retry_sleep_s,
        )
        phi_ic = parse_binary_int_key(content, "phi_ic")
        return {"phi_ic": phi_ic, "raw": content, "error": ""}
    except Exception as e:  # noqa: BLE001
        return {"phi_ic": "unknown", "raw": "", "error": f"{type(e).__name__}: {e}"}


__all__ = ["METRIC_NAME", "AMBIGUITY_TYPE", "RESULT_FIELDS", "PROMPT_VARIANTS", "run_variant"]
