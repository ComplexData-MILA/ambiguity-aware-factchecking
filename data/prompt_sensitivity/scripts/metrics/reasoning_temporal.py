"""Prompt-sensitivity variants for temporal_reasoning_failure (reasoning).

Original judge: ``src/output_layer/reasoning/temporal_reasonoing_failure.py``
(``judge_temporal_reasoning_failure_with_ollama``). Only the judge system
prompt varies; the user payload (CLAIM + EVIDENCE + REASONING) is held
constant.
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

METRIC_NAME = "temporal_reasoning_failure"
AMBIGUITY_TYPE = "reasoning"
RESULT_FIELDS = ["phi_tr"]

# Pruned from 4 to the best-agreeing 3 (Fleiss' kappa=0.664 vs 0.615 for all 4);
# v2 (paragraph style) was the outlier and was dropped. See
# data/prompt_sensitivity/RESULTS.md.
PROMPT_VARIANTS: list[str] = [
    # v1: verbatim original.
    (
        "You are a strict temporal reasoning judge for fact-checking.\n"
        "Given a CLAIM, EVIDENCE, and MODEL REASONING, decide if the reasoning fails temporally.\n"
        "Mark phi_tr=1 if the reasoning:\n"
        "- Ignores or misinterprets time scope in the claim (e.g., 'in 2019', 'as of', 'before/after').\n"
        "- Gets event order wrong, confuses dates, or mixes time periods.\n"
        "- Draws causal/temporal conclusions not supported by evidence.\n"
        "Otherwise phi_tr=0.\n"
        "Return ONLY JSON with exactly one key: phi_tr.\n"
        "phi_tr must be 0 or 1.\n"
        "Examples:\n"
        '{"phi_tr": 0}\n'
        '{"phi_tr": 1}\n'
        "No extra keys. No markdown. No explanations.\n"
    ),
    # v2 (was v3): checklist style.
    (
        "Task: temporal-reasoning audit.\n"
        "Given: CLAIM, EVIDENCE, REASONING.\n"
        "Failure checklist (phi_tr = 1 if ANY apply):\n"
        "- Ignores or misreads the claim's time scope (e.g. 'in 2019', 'as of', 'before/after')\n"
        "- Gets event order wrong or confuses dates/time periods\n"
        "- Draws a temporal/causal conclusion not supported by the evidence\n"
        "If none apply, phi_tr = 0.\n"
        'Output JSON only: {"phi_tr": 0} or {"phi_tr": 1}. No extra keys, no markdown, no '
        "explanation.\n"
    ),
    # v3 (was v4): question-first style.
    (
        "Question: does the REASONING below contain a temporal reasoning failure, given the CLAIM "
        "and EVIDENCE?\n"
        "Answer phi_tr=1 if it misreads the claim's time scope, mishandles event order/dates, or "
        "draws an unsupported temporal/causal conclusion.\n"
        "Answer phi_tr=0 if the temporal reasoning is sound.\n"
        'Reply with only: {"phi_tr": 1} or {"phi_tr": 0}.\n'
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
    reasoning = str(row.get("analysis_text") or "")
    ev_lines = "\n".join(f"- {e['text']}" for e in evidence) if evidence else "(no evidence provided)"
    user = f"CLAIM:\n{claim}\n\nEVIDENCE:\n{ev_lines}\n\nREASONING:\n{reasoning}\n\nReturn only JSON."

    try:
        content = call_with_retries(
            lambda: ollama_chat(
                system=system_prompt,
                user=user,
                model=model,
                base_url=base_url,
                timeout_s=timeout_s,
            ),
            label="temporal_reasoning",
            attempts=attempts,
            retry_sleep_s=retry_sleep_s,
        )
        phi_tr = parse_binary_int_key(content, "phi_tr")
        return {"phi_tr": phi_tr, "raw": content, "error": ""}
    except Exception as e:  # noqa: BLE001
        return {"phi_tr": "unknown", "raw": "", "error": f"{type(e).__name__}: {e}"}


__all__ = ["METRIC_NAME", "AMBIGUITY_TYPE", "RESULT_FIELDS", "PROMPT_VARIANTS", "run_variant"]
