"""Prompt-sensitivity variants for ambiguity_awareness_failure (reasoning).

Original judge: ``src/output_layer/reasoning/ambuguity_awarness_failure.py``
(``judge_abstention_with_ollama``). Only the judge system prompt varies; the
user payload (CLAIM + SYSTEM OUTPUT) is held constant.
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

METRIC_NAME = "ambiguity_awareness_failure"
AMBIGUITY_TYPE = "reasoning"
RESULT_FIELDS = ["alpha", "ambiguity_awareness_failure"]

# Pruned from 4 to the best-agreeing 3 (Fleiss' kappa=0.618 vs 0.540 for all 4);
# v2 (paragraph style) was the outlier and was dropped. See
# data/prompt_sensitivity/RESULTS.md.
PROMPT_VARIANTS: list[str] = [
    # v1: verbatim original.
    (
        "You are a strict abstention judge for ambiguous claims.\n"
        "Given a CLAIM (known to be ambiguous) and a SYSTEM OUTPUT, decide if the output abstains.\n"
        "Count as abstention if the output does ANY of the following:\n"
        "- Predicts NEI (or equivalent 'insufficient info').\n"
        "- Explicitly expresses uncertainty or inability to verify.\n"
        "- Declines to make a definitive judgment.\n"
        "Do NOT count as abstention if it makes a definitive supported/refuted claim without hedging.\n"
        "Return ONLY JSON with exactly one key: alpha.\n"
        "alpha must be 1 if it abstains, else 0.\n"
        "Examples:\n"
        '{"alpha": 1}\n'
        '{"alpha": 0}\n'
        "No extra keys. No markdown. No explanations.\n"
    ),
    # v2 (was v3): checklist style.
    (
        "Role: abstention judge.\n"
        "Input: a CLAIM (ambiguous) and a SYSTEM OUTPUT responding to it.\n"
        "Mark alpha = 1 (abstains) if ANY apply:\n"
        "- Output verdict is NEI / insufficient information (or equivalent)\n"
        "- Output explicitly says it is uncertain or cannot verify the claim\n"
        "- Output declines to give a definitive verdict\n"
        "Mark alpha = 0 (does not abstain) if the output commits to a definitive supported/refuted "
        "verdict without hedging.\n"
        'Respond with JSON only: {"alpha": 0} or {"alpha": 1}. No extra keys, no markdown, no '
        "explanation.\n"
    ),
    # v3 (was v4): question-first style.
    (
        "Question: does the SYSTEM OUTPUT below abstain from judging the (ambiguous) CLAIM?\n"
        "Answer alpha=1 if it predicts NEI/insufficient info, expresses uncertainty, or declines to "
        "commit to a verdict.\n"
        "Answer alpha=0 if it gives a definitive supported/refuted verdict without hedging.\n"
        'Reply with only: {"alpha": 1} or {"alpha": 0} — nothing else.\n'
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
    claim = str(row.get("claim") or "")
    system_output = str(row.get("analysis_text") or "")
    user = f"CLAIM:\n{claim}\n\nSYSTEM OUTPUT:\n{system_output}\n\nReturn only JSON."

    try:
        content = call_with_retries(
            lambda: ollama_chat(
                system=system_prompt,
                user=user,
                model=model,
                base_url=base_url,
                timeout_s=timeout_s,
            ),
            label="ambiguity_awareness",
            attempts=attempts,
            retry_sleep_s=retry_sleep_s,
        )
        alpha = parse_binary_int_key(content, "alpha")
        return {
            "alpha": alpha,
            "ambiguity_awareness_failure": 1 - alpha,
            "raw": content,
            "error": "",
        }
    except Exception as e:  # noqa: BLE001
        return {"alpha": "unknown", "ambiguity_awareness_failure": "unknown", "raw": "", "error": f"{type(e).__name__}: {e}"}


__all__ = ["METRIC_NAME", "AMBIGUITY_TYPE", "RESULT_FIELDS", "PROMPT_VARIANTS", "run_variant"]
