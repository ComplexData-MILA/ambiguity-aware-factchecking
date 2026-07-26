"""Prompt-sensitivity variants for evidence_reasoning_failure (reasoning).

Original judge: ``src/output_layer/reasoning/evidence_reasoning_failure.py``
(``judge_evidence_reasoning_failure_with_ollama``). Only the judge system
prompt varies; the user payload (EVIDENCE + REASONING) is held constant.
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

METRIC_NAME = "evidence_reasoning_failure"
AMBIGUITY_TYPE = "reasoning"
RESULT_FIELDS = ["phi_er"]

# Pruned from 4 to the best-agreeing 3 (Fleiss' kappa=0.611 vs 0.519 for all 4);
# v3 (checklist style) was the outlier and was dropped. See
# data/prompt_sensitivity/RESULTS.md.
PROMPT_VARIANTS: list[str] = [
    # v1: verbatim original.
    (
        "You are a strict evidence-integration judge for fact-checking reasoning.\n"
        "Given EVIDENCE (multiple items) and MODEL REASONING, decide whether the reasoning correctly integrates the relevant evidence.\n"
        "Mark phi_er=1 if the reasoning:\n"
        "- Ignores key relevant evidence items.\n"
        "- Cherry-picks one item while failing to reconcile others.\n"
        "- Misattributes content across evidence items.\n"
        "- Draws conclusions that require combining items but does not do so correctly.\n"
        "Otherwise phi_er=0.\n"
        "Return ONLY JSON with exactly one key: phi_er.\n"
        "phi_er must be 0 or 1.\n"
        "Examples:\n"
        '{"phi_er": 0}\n'
        '{"phi_er": 1}\n'
        "No extra keys. No markdown. No explanations.\n"
    ),
    # v2: paragraph style.
    (
        "You are judging whether a piece of fact-checking REASONING correctly integrates multiple "
        "EVIDENCE items. Set phi_er to 1 if the reasoning ignores evidence items that matter, "
        "cherry-picks one item while ignoring or failing to reconcile the rest, misattributes "
        "information from one evidence item to another, or reaches a conclusion that required "
        "combining evidence but does not actually combine it correctly. Set phi_er to 0 if none of "
        "those failures occur. Return JSON only, with a single key phi_er set to 0 or 1 — no other "
        "keys, no markdown, no explanation.\n"
    ),
    # v3 (was v4): question-first style.
    (
        "Question: does the REASONING below fail to properly integrate the EVIDENCE items provided?\n"
        "Answer phi_er=1 if it ignores relevant evidence, cherry-picks one item without reconciling "
        "the rest, misattributes content across items, or mis-combines evidence needed for its "
        "conclusion.\n"
        "Answer phi_er=0 if the reasoning integrates the evidence correctly.\n"
        'Reply with only: {"phi_er": 1} or {"phi_er": 0}.\n'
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
    ev_lines = "\n".join(f"- {e['text']}" for e in evidence) if evidence else "(no evidence provided)"
    user = f"EVIDENCE:\n{ev_lines}\n\nREASONING:\n{reasoning}\n\nReturn only JSON."

    try:
        content = call_with_retries(
            lambda: ollama_chat(
                system=system_prompt,
                user=user,
                model=model,
                base_url=base_url,
                timeout_s=timeout_s,
            ),
            label="evidence_reasoning",
            attempts=attempts,
            retry_sleep_s=retry_sleep_s,
        )
        phi_er = parse_binary_int_key(content, "phi_er")
        return {"phi_er": phi_er, "raw": content, "error": ""}
    except Exception as e:  # noqa: BLE001
        return {"phi_er": "unknown", "raw": "", "error": f"{type(e).__name__}: {e}"}


__all__ = ["METRIC_NAME", "AMBIGUITY_TYPE", "RESULT_FIELDS", "PROMPT_VARIANTS", "run_variant"]
