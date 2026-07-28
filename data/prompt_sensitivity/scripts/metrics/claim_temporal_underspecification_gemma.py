"""gemma2:9b variant of temporal_underspecification.

Cross-model check (see RESULTS.md) found gemma2:9b consistently returns
date-like numbers (e.g. 20231026, 2023) for keys named ``D_time``/``M_time``
-- it appears to associate those specific short key names with literal
dates, ignoring the "0 to 1" instruction entirely, regardless of JSON-schema
``minimum``/``maximum`` bounds. Renaming the keys to ``dependence``/
``specification`` (tested directly against gemma2:9b) fixes this immediately.
Same criteria/logic/anchors as claim_temporal_underspecification.py --
only the wire-format JSON key names differ, kept in a separate file (per
the "same logic, different key names for gemma2" approach -- not editing
production src/ or the llama3.1:8b sandbox module) so the llama3.1:8b
version stays untouched.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

_METRICS_DIR = Path(__file__).resolve().parent
_SCRIPTS_DIR = _METRICS_DIR.parent
_REPO_ROOT = _SCRIPTS_DIR.parents[1]
for _p in (str(_SCRIPTS_DIR), str(_REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from ollama_common import (  # noqa: E402
    OLLAMA_TIMEOUT_S,
    call_with_retries,
    ollama_chat,
    parse_float_key,
)
from src.input_layer.specification.temporal_underspecification import (  # noqa: E402
    clean_claim,
    temporal_heuristics,
)

OLLAMA_MODEL = "gemma2:9b"

METRIC_NAME = "temporal_underspecification"
AMBIGUITY_TYPE = "claim"
RESULT_FIELDS = ["d_time", "m_time", "temporal_underspecification"]

SYSTEM_MESSAGE = (
    "You are a strict temporal underspecification judge. "
    "Return only valid JSON with keys: dependence and specification, each a number between 0 "
    "and 1. No explanations, no markdown, no code fences."
)

_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "dependence": {"type": "number"},
        "specification": {"type": "number"},
    },
    "required": ["dependence", "specification"],
    "additionalProperties": False,
}

_FEWSHOT_EXAMPLES = (
    "\n\nWorked examples (for calibration only -- score the actual claim below independently):\n"
    'Claim: "Unemployment in the US reached 14.7% in April 2020." -> {"dependence": 1.0, '
    '"specification": 1.0} (explicit date "April 2020"; the statistic changes over time, but '
    "since it IS anchored, underspecification is low).\n"
    'Claim: "The president is popular." -> {"dependence": 1.0, "specification": 0.0} (no date/'
    "time reference anywhere -- approval ratings genuinely change over time, so this IS "
    "underspecified).\n"
    'Claim: "Water boils at 100 degrees Celsius at sea level." -> {"dependence": 0.0, '
    '"specification": 0.0} (no anchor, but also no temporal dependence at all -- a physical '
    "constant true at any time, so underspecification is low despite the missing anchor).\n"
    'Claim: "Cases have recently increased." -> {"dependence": 1.0, "specification": 0.5} '
    '("recently" is a vague, not explicit, anchor).\n'
    'Claim: "SARS-CoV-2 entry factors are expressed in rat brain vasculature." -> '
    '{"dependence": 0.0, "specification": 0.0} (no anchor, but a biological finding true '
    "regardless of when it is observed, so underspecification is low).\n"
    'Claim: "Niclosamide inhibits SARS-CoV-2 entry by blocking internalization through a '
    'pH-dependent endocytic pathway." -> {"dependence": 0.0, "specification": 0.0} (a claim about '
    "a molecule's mechanism of action -- how a drug or protein interacts with a virus at the "
    "biochemical level -- describes a fixed causal/structural fact, not something that changes "
    "over time. This holds even when the wording sounds like a study finding (\"displays,\" "
    "\"targets,\" \"hijacks,\" \"blocks\"); score dependence=0.0 for mechanism-of-action claims "
    "regardless of phrasing).\n"
)

PROMPT_VARIANTS: list[str] = [
    # v1: verbatim original + few-shot examples (dependence/specification key names).
    (
        "You are a temporal underspecification judge for factual claims. Given a claim and "
        "heuristic indicators, assign two scores between 0 and 1: dependence(c) for temporal "
        "dependence and specification(c) for temporal specification. Use 1.0 for an explicit "
        "temporal anchor, 0.5 for a vague temporal anchor, and 0.0 for no anchor. Use 1.0 for "
        "claims whose truth is highly time dependent, 0.8 for claims that are likely time "
        "sensitive, and 0.0 for time-invariant claims. Return only valid JSON with keys: "
        "dependence, specification."
        + _FEWSHOT_EXAMPLES
    ),
    # v2: paragraph restructure + few-shot examples.
    (
        "Your task is to score temporal underspecification for a factual claim, using the claim "
        "itself plus some heuristic signals. Produce two numbers between 0 and 1: "
        "specification(c), how temporally specific/anchored the claim already is, and "
        "dependence(c), how much the claim's truth actually depends on timing. For "
        "specification: score 1.0 if there's an explicit temporal anchor (a date, year, or "
        "specific time reference), 0.5 if the anchor is only vague (e.g. 'recently'), and 0.0 if "
        "there's no temporal anchor at all. For dependence: score 1.0 if the claim's truth is "
        "highly time-dependent, 0.8 if it's likely time-sensitive, and 0.0 if the claim is "
        "time-invariant. Return only valid JSON with the keys dependence and specification."
        + _FEWSHOT_EXAMPLES
    ),
    # v3: checklist style + few-shot examples.
    (
        "Task: temporal underspecification scoring.\n"
        "Given: a claim + heuristic signals.\n"
        "Produce two scores in [0,1]:\n"
        "dependence (temporal dependence):\n"
        "- 1.0 = claim's truth is highly time-dependent\n"
        "- 0.8 = claim is likely time-sensitive\n"
        "- 0.0 = claim is time-invariant\n"
        "specification (temporal specification):\n"
        "- 1.0 = explicit temporal anchor present\n"
        "- 0.5 = only a vague temporal anchor present\n"
        "- 0.0 = no temporal anchor\n"
        "Output: valid JSON only, keys dependence and specification."
        + _FEWSHOT_EXAMPLES
    ),
]


def clamp01(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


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
    variant_prompt = PROMPT_VARIANTS[variant_idx]
    claim_clean = clean_claim(str(row.get("claim") or ""))
    heuristics = temporal_heuristics(claim_clean)
    heuristics_text = json.dumps(heuristics, ensure_ascii=False)
    data_block = (
        "Claim:\n" + claim_clean + "\n\n"
        "Heuristic signals:\n" + heuristics_text + "\n\n"
        "Respond with JSON only."
    )
    user = variant_prompt + "\n\n" + data_block

    try:
        content = call_with_retries(
            lambda: ollama_chat(
                system=SYSTEM_MESSAGE,
                user=user,
                model=model,
                base_url=base_url,
                timeout_s=timeout_s,
                response_format=_JSON_SCHEMA,
            ),
            label="temporal_underspecification_gemma",
            attempts=attempts,
            retry_sleep_s=retry_sleep_s,
        )
        d_time = clamp01(parse_float_key(content, "dependence") or 0.0)
        m_time = clamp01(parse_float_key(content, "specification") or 0.0)
        return {
            "d_time": d_time,
            "m_time": m_time,
            "temporal_underspecification": d_time * (1.0 - m_time),
            "raw": content,
            "error": "",
        }
    except Exception as e:  # noqa: BLE001
        return {
            "d_time": "unknown",
            "m_time": "unknown",
            "temporal_underspecification": "unknown",
            "raw": "",
            "error": f"{type(e).__name__}: {e}",
        }


__all__ = ["METRIC_NAME", "AMBIGUITY_TYPE", "RESULT_FIELDS", "PROMPT_VARIANTS", "run_variant"]
