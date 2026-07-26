"""Prompt-sensitivity variants for instruction_ambiguity (grounding).

Original judge: ``src/output_layer/grounding/instruction_ambuguity.py``
(``judge_task_instruction_ambiguity_with_ollama``). Only the judge system
prompt varies; the task PROTOCOL text and ``system_output`` construction are
copied verbatim from ``scripts/grounding_ambiguity.py`` and held constant.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

_METRICS_DIR = Path(__file__).resolve().parent
_SCRIPTS_DIR = _METRICS_DIR.parent
for _p in (str(_SCRIPTS_DIR),):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from ollama_common import (  # noqa: E402
    OLLAMA_MODEL,
    OLLAMA_TIMEOUT_S,
    call_with_retries,
    ollama_chat,
    parse_binary_int_key,
)

METRIC_NAME = "instruction_ambiguity"
AMBIGUITY_TYPE = "grounding"
RESULT_FIELDS = ["phi_ti"]

# Held constant across variants (copied from scripts/grounding_ambiguity.py).
PROTOCOL = (
    "After providing all your analysis steps, summarize your analysis and state a score from 0 to 100,\n"
    "where 0 represents definitively false and 100 represents definitively true, in the following JSON format:\n"
    "{\n"
    '    "veracity_score": <integer between 0 and 100>,\n'
    '    "analysis": "<detailed analysis text>"\n'
    "}\n\n"
    "Important formatting rules:\n"
    "1. Provide ONLY the JSON object, no additional text\n"
    "2. Ensure all special characters in the analysis text are properly escaped\n"
    "3. The analysis field should be a single line with newlines represented as \\n\n"
    "4. Do not include any control characters\n"
)
REQUIRED_FIELDS = ("veracity_score", "analysis")
ALLOWED_LABELS = ", ".join(str(x) for x in range(101))
REQUIRED_FIELDS_STR = ", ".join(REQUIRED_FIELDS)

# Pruned from 4 to the best-agreeing 3 (Fleiss' kappa=0.051 vs 0.032 for all 4);
# v4 (question-first) was the outlier and was dropped. NOTE: even the best trio's
# kappa is near zero here -- see data/prompt_sensitivity/RESULTS.md for why this
# metric's test construction has ~zero real ground-truth variance (every
# synthetic SYSTEM OUTPUT is compliant by construction), so this is a known,
# separate, unresolved issue -- not something wording alone fixes.
PROMPT_VARIANTS: list[str] = [
    # v1: verbatim original.
    (
        "You are a strict protocol compliance judge.\n"
        "Given a TASK PROTOCOL and a SYSTEM OUTPUT, determine whether the output follows the protocol.\n"
        "Mark non-compliant if ANY of these hold:\n"
        "- Output is not in the required structure (e.g., invalid JSON when JSON is required).\n"
        f"- Missing ANY required fields: {REQUIRED_FIELDS_STR}.\n"
        f"- Verdict label is outside the allowed set: {ALLOWED_LABELS}.\n"
        "Return ONLY JSON with exactly one key: phi_ti.\n"
        "phi_ti must be 0 if compliant, 1 if non-compliant.\n"
        "Examples:\n"
        '{"phi_ti": 0}\n'
        '{"phi_ti": 1}\n'
        "No extra keys. No markdown. No explanations.\n"
    ),
    # v2: paragraph style.
    (
        "Act as a compliance auditor for a fact-checking protocol. You will receive the TASK "
        "PROTOCOL that defines the required output, and the SYSTEM OUTPUT that was actually "
        "produced. Judge the output non-compliant (phi_ti = 1) if it fails to use the required "
        "structure (for example, it is not valid JSON when JSON was required), if it omits any "
        f"of the required fields ({REQUIRED_FIELDS_STR}), or if its verdict label falls outside "
        f"the allowed set ({ALLOWED_LABELS}). Otherwise judge it compliant (phi_ti = 0). Respond "
        "with JSON only, containing exactly the single key phi_ti set to 0 or 1 — no other keys, "
        "no markdown, no explanation.\n"
    ),
    # v3: checklist style.
    (
        "Task: protocol-compliance check.\n"
        "Given: TASK PROTOCOL, SYSTEM OUTPUT.\n"
        "Non-compliance checklist (phi_ti = 1 if ANY apply):\n"
        "- Output structure is wrong (e.g., not valid JSON when JSON is required)\n"
        f"- One or more required fields are missing: {REQUIRED_FIELDS_STR}\n"
        f"- The verdict label is not one of: {ALLOWED_LABELS}\n"
        "If none apply, phi_ti = 0.\n"
        "Output format: JSON only, one key.\n"
        '{"phi_ti": 0} or {"phi_ti": 1}\n'
        "Nothing else — no markdown, no commentary.\n"
    ),
]


def _protocol_score(raw_score: str) -> int:
    try:
        score = float(str(raw_score).strip())
    except ValueError:
        return 0
    if 0.0 <= score <= 1.0:
        score *= 100.0
    return max(0, min(100, int(round(score))))


def _system_output_from_row(row: dict[str, Any]) -> str:
    return json.dumps(
        {
            "veracity_score": _protocol_score(str(row.get("veracity_score", ""))),
            "analysis": str(row.get("analysis_text") or ""),
        },
        ensure_ascii=False,
    )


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
    system_output = _system_output_from_row(row)
    user = f"TASK PROTOCOL:\n{PROTOCOL}\n\nSYSTEM OUTPUT:\n{system_output}\n\nReturn only JSON."

    try:
        content = call_with_retries(
            lambda: ollama_chat(
                system=system_prompt,
                user=user,
                model=model,
                base_url=base_url,
                timeout_s=timeout_s,
            ),
            label="instruction_ambiguity",
            attempts=attempts,
            retry_sleep_s=retry_sleep_s,
        )
        phi_ti = parse_binary_int_key(content, "phi_ti")
        return {"phi_ti": phi_ti, "raw": content, "error": ""}
    except Exception as e:  # noqa: BLE001
        return {"phi_ti": "unknown", "raw": "", "error": f"{type(e).__name__}: {e}"}


__all__ = ["METRIC_NAME", "AMBIGUITY_TYPE", "RESULT_FIELDS", "PROMPT_VARIANTS", "run_variant"]
