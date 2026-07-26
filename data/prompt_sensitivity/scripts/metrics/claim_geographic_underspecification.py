"""Prompt-sensitivity variants for geographic_underspecification (claim / intrinsic).

Original judge: ``src/input_layer/specification/geographic_underspecification.py``
(``_ollama_chat_geographic``). Only the long D_geo/M_geo instructional prompt
text varies across the 4 variants; the short strict system message, the
heuristic-signal computation (unmodified public ``geographic_heuristics``),
and the claim/heuristics data block are held constant.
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
from src.input_layer.specification.geographic_underspecification import (  # noqa: E402
    clean_claim,
    geographic_heuristics,
)

METRIC_NAME = "geographic_underspecification"
AMBIGUITY_TYPE = "claim"
RESULT_FIELDS = ["d_geo", "m_geo", "geographic_underspecification"]

# Held constant across variants (verbatim from geographic_underspecification.py).
SYSTEM_MESSAGE = (
    "You are a strict geographic underspecification judge. "
    "Return only valid JSON with keys: D_geo and M_geo. "
    "No explanations, no markdown, no code fences."
)

_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "D_geo": {"type": "number"},
        "M_geo": {"type": "number"},
    },
    "required": ["D_geo", "M_geo"],
    "additionalProperties": False,
}

# Pruned from 4 to the best-agreeing 3 (ICC(2,1)=0.569 vs 0.227 for all 4); v3
# (checklist style) was the outlier and was dropped. See
# data/prompt_sensitivity/RESULTS.md.
PROMPT_VARIANTS: list[str] = [
    # v1: verbatim original.
    (
        "You are a geographic underspecification judge for factual claims. Given a claim and "
        "heuristic indicators, assign two scores between 0 and 1: D_geo(c) for geographic "
        "dependence and M_geo(c) for geographic specification. Use 1.0 for an explicit geographic "
        "anchor, 0.5 for a vague geographic anchor, and 0.0 for no anchor. Use 1.0 for claims whose "
        "truth is highly location dependent, 0.8 for claims that are likely jurisdiction-sensitive, "
        "and 0.0 for location-invariant claims. Return only valid JSON with keys: D_geo, M_geo."
    ),
    # v2: paragraph restructure.
    (
        "Your task is to score geographic underspecification for a factual claim. You'll get the "
        "claim itself plus some heuristic signals. Produce two numbers between 0 and 1: M_geo(c), "
        "how geographically specific/anchored the claim already is, and D_geo(c), how much the "
        "claim's truth actually depends on geography. For M_geo: score 1.0 if there's an explicit "
        "geographic anchor (a named place), 0.5 if the anchor is only vague (e.g. 'some "
        "countries'), and 0.0 if there's no geographic anchor at all. For D_geo: score 1.0 if the "
        "claim's truth is highly location-dependent, 0.8 if it's likely jurisdiction-sensitive "
        "(e.g. laws, policy), and 0.0 if the claim is location-invariant. Return only valid JSON "
        "with the keys D_geo and M_geo."
    ),
    # v3 (was v4): question-first style.
    (
        "Questions to answer about the claim below (using the heuristic signals as a guide):\n"
        "(1) M_geo — how geographically specified is it? 1.0 if it names an explicit place, 0.5 if "
        "only vaguely located (e.g. 'some countries'), 0.0 if not located at all.\n"
        "(2) D_geo — how much does its truth depend on geography? 1.0 if highly "
        "location-dependent, 0.8 if jurisdiction-sensitive, 0.0 if location-invariant.\n"
        'Answer with only valid JSON: {"D_geo": <0-1>, "M_geo": <0-1>}.'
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
    heuristics = geographic_heuristics(claim_clean)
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
            label="geographic_underspecification",
            attempts=attempts,
            retry_sleep_s=retry_sleep_s,
        )
        d_geo = clamp01(parse_float_key(content, "D_geo") or 0.0)
        m_geo = clamp01(parse_float_key(content, "M_geo") or 0.0)
        return {
            "d_geo": d_geo,
            "m_geo": m_geo,
            "geographic_underspecification": d_geo * (1.0 - m_geo),
            "raw": content,
            "error": "",
        }
    except Exception as e:  # noqa: BLE001
        return {
            "d_geo": "unknown",
            "m_geo": "unknown",
            "geographic_underspecification": "unknown",
            "raw": "",
            "error": f"{type(e).__name__}: {e}",
        }


__all__ = ["METRIC_NAME", "AMBIGUITY_TYPE", "RESULT_FIELDS", "PROMPT_VARIANTS", "run_variant"]
