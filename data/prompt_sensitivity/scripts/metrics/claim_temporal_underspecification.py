"""Prompt-sensitivity variants for temporal_underspecification (claim / intrinsic).

Original judge: ``src/input_layer/specification/temporal_underspecification.py``
(``_ollama_chat_temporal``). Only the long D_time/M_time instructional prompt
text varies across the 4 variants; the short strict system message, the
heuristic-signal computation (unmodified public ``temporal_heuristics``), and
the claim/heuristics data block are held constant.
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
    OLLAMA_MODEL,
    OLLAMA_TIMEOUT_S,
    call_with_retries,
    ollama_chat,
    parse_float_key,
)
from src.input_layer.specification.temporal_underspecification import (  # noqa: E402
    clean_claim,
    temporal_heuristics,
)

METRIC_NAME = "temporal_underspecification"
AMBIGUITY_TYPE = "claim"
RESULT_FIELDS = ["d_time", "m_time", "temporal_underspecification"]

# Held constant across variants (verbatim from temporal_underspecification.py).
SYSTEM_MESSAGE = (
    "You are a strict temporal underspecification judge. "
    "Return only valid JSON with keys: D_time and M_time. "
    "No explanations, no markdown, no code fences."
)

_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "D_time": {"type": "number"},
        "M_time": {"type": "number"},
    },
    "required": ["D_time", "M_time"],
    "additionalProperties": False,
}

# Pruned from 4 to the best-agreeing 3 (ICC(2,1)=0.549 vs 0.304 for all 4); v4
# (question-first style) was the outlier and was dropped. See
# data/prompt_sensitivity/RESULTS.md.
PROMPT_VARIANTS: list[str] = [
    # v1: verbatim original.
    (
        "You are a temporal underspecification judge for factual claims. Given a claim and "
        "heuristic indicators, assign two scores between 0 and 1: D_time(c) for temporal "
        "dependence and M_time(c) for temporal specification. Use 1.0 for an explicit temporal "
        "anchor, 0.5 for a vague temporal anchor, and 0.0 for no anchor. Use 1.0 for claims whose "
        "truth is highly time dependent, 0.8 for claims that are likely time sensitive, and 0.0 "
        "for time-invariant claims. Return only valid JSON with keys: D_time, M_time."
    ),
    # v2: paragraph restructure.
    (
        "Your task is to score temporal underspecification for a factual claim, using the claim "
        "itself plus some heuristic signals. Produce two numbers between 0 and 1: M_time(c), how "
        "temporally specific/anchored the claim already is, and D_time(c), how much the claim's "
        "truth actually depends on timing. For M_time: score 1.0 if there's an explicit temporal "
        "anchor (a date, year, or specific time reference), 0.5 if the anchor is only vague (e.g. "
        "'recently'), and 0.0 if there's no temporal anchor at all. For D_time: score 1.0 if the "
        "claim's truth is highly time-dependent, 0.8 if it's likely time-sensitive, and 0.0 if the "
        "claim is time-invariant. Return only valid JSON with the keys D_time and M_time."
    ),
    # v3: checklist style.
    (
        "Task: temporal underspecification scoring.\n"
        "Given: a claim + heuristic signals.\n"
        "Produce two scores in [0,1]:\n"
        "D_time (temporal dependence):\n"
        "- 1.0 = claim's truth is highly time-dependent\n"
        "- 0.8 = claim is likely time-sensitive\n"
        "- 0.0 = claim is time-invariant\n"
        "M_time (temporal specification):\n"
        "- 1.0 = explicit temporal anchor present\n"
        "- 0.5 = only a vague temporal anchor present\n"
        "- 0.0 = no temporal anchor\n"
        "Output: valid JSON only, keys D_time and M_time."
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
            label="temporal_underspecification",
            attempts=attempts,
            retry_sleep_s=retry_sleep_s,
        )
        d_time = clamp01(parse_float_key(content, "D_time") or 0.0)
        m_time = clamp01(parse_float_key(content, "M_time") or 0.0)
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
