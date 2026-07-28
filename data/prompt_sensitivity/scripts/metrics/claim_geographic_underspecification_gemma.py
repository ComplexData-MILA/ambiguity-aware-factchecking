"""gemma2:9b variant of geographic_underspecification.

Cross-model check (see RESULTS.md) found gemma2:9b returns out-of-range
numbers (e.g. 103, 2) for keys named ``D_geo``/``M_geo`` under JSON-schema
constrained decoding, ignoring the "0 to 1" instruction, regardless of
schema ``minimum``/``maximum`` bounds. Renaming the keys to ``dependence``/
``specification`` (tested directly against gemma2:9b, same fix that worked
for temporal_underspecification) fixes this. Same criteria/logic/anchors as
claim_geographic_underspecification.py -- only the wire-format JSON key
names differ, kept in a separate file so the llama3.1:8b sandbox module
stays untouched.
"""

from __future__ import annotations

import json
import re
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
from src.input_layer.specification.geographic_underspecification import (  # noqa: E402
    EXPLICIT_LOCATION_RE,
    GEO_SENSITIVE_RE,
    PLACE_NAME_RE,
    VAGUE_LOCATION_RE,
    words_in_text,
)
from src.input_layer.specification.geographic_underspecification import (  # noqa: E402
    clean_claim,
)

OLLAMA_MODEL = "gemma2:9b"

# Sandbox-local fix, isolated to this gemma-only file (does not touch
# production src/ or the llama3.1:8b sandbox module). The real
# geographic_heuristics() regex misses demonyms ("American", "Indian") and
# short place mentions ("England") as anchors -- this mattered little for
# llama3.1:8b (tested and reverted there) but is the dominant driver of
# v1's failure on FEVER under gemma2:9b specifically (v1 scores claims like
# "Page Hamilton is American." as highly underspecified, 0.8, while v2
# correctly recognizes the anchor and scores 0.0).
_DEMONYM_RE = re.compile(
    r"\b(?:american|british|chinese|indian|italian|german|french|russian|japanese|korean|"
    r"canadian|australian|spanish|brazilian|mexican|ukrainian|iranian|iraqi|irish|swedish|"
    r"norwegian|polish|dutch|european|african|asian|england|scotland|wales)\b",
    flags=re.IGNORECASE,
)
_INSTITUTION_OR_REGION_RE = re.compile(
    r"\b(?:who|cdc|fda|ema|eu|un|nih|nato|world\s+health\s+organization|"
    r"centers?\s+for\s+disease\s+control|food\s+and\s+drug\s+administration|"
    r"european\s+medicines\s+agency|european\s+union|united\s+nations|world\s+bank|"
    r"united\s+states|north\s+carolina|south\s+carolina|[a-z]+\s+carolina)\b",
    flags=re.IGNORECASE,
)


def geographic_heuristics(claim: str) -> dict[str, Any]:
    explicit_anchor = bool(
        EXPLICIT_LOCATION_RE.search(claim)
        or PLACE_NAME_RE.search(claim)
        or _DEMONYM_RE.search(claim)
        or _INSTITUTION_OR_REGION_RE.search(claim)
    )
    vague_anchor = bool(VAGUE_LOCATION_RE.search(claim))
    sensitive = bool(GEO_SENSITIVE_RE.search(claim))
    geo_words = len(words_in_text(claim))
    return {
        "explicit_geo_anchor": explicit_anchor,
        "vague_geo_anchor": vague_anchor,
        "geo_sensitive_terms": sensitive,
        "geo_sensitive_density": 1.0 if sensitive else 0.0,
        "geo_word_count": geo_words,
        "heuristic_D_geo": 1.0 if explicit_anchor or vague_anchor or sensitive else 0.0,
        "heuristic_M_geo": 1.0 if explicit_anchor else 0.5 if vague_anchor else 0.0,
    }

METRIC_NAME = "geographic_underspecification"
AMBIGUITY_TYPE = "claim"
RESULT_FIELDS = ["d_geo", "m_geo", "geographic_underspecification"]

SYSTEM_MESSAGE = (
    "You are a strict geographic underspecification judge. "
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
    'Claim: "The unemployment rate in France reached 8% in 2023." -> {"dependence": 1.0, '
    '"specification": 1.0} (explicit named place "France"; the statistic is inherently '
    "location-dependent, but since it IS anchored, underspecification is low).\n"
    'Claim: "The FDA approved a new vaccine for use in the United States." -> {"dependence": '
    '1.0, "specification": 1.0} (explicit anchor: a named institution/country counts as an '
    "explicit anchor, not just a bare place name).\n"
    'Claim: "Hospitals do not have enough beds to handle a severe pandemic outbreak." -> '
    '{"dependence": 0.8, "specification": 0.0} (no place or institution named anywhere -- '
    "hospital capacity is genuinely jurisdiction-sensitive policy, so this IS underspecified).\n"
    'Claim: "The rat brain vasculature expresses ACE2 receptors that facilitate viral entry." -> '
    '{"dependence": 0.0, "specification": 0.0} (no anchor, but also no geographic dependence at '
    "all -- this is a biological finding true regardless of location, so underspecification is "
    "low despite the missing anchor).\n"
    'Claim: "Vaccination rates have increased across several countries this year." -> '
    '{"dependence": 1.0, "specification": 0.5} ("several countries" is a vague, not explicit, '
    "anchor).\n"
    'Claim: "A new antiviral drug reduces symptom duration in a phase 2 clinical trial." -> '
    '{"dependence": 0.0, "specification": 0.0} (no anchor, but claims about a drug/vaccine/'
    "treatment's clinical or biological efficacy are location-invariant -- the trial happened "
    "somewhere, but the drug's effect on the human body does not depend on geography. Do NOT "
    "score dependence=0.8 for treatment/vaccine/testing-method claims just because they involve "
    "institutions, trials, or medical products; that jurisdiction-sensitive score is reserved for "
    "policy, capacity, or legal claims (e.g. hospital beds, quarantine rules), not clinical "
    "efficacy.\n"
)

PROMPT_VARIANTS: list[str] = [
    # v1: verbatim original + few-shot examples (dependence/specification key names).
    (
        "You are a geographic underspecification judge for factual claims. Given a claim and "
        "heuristic indicators, assign two scores between 0 and 1: dependence(c) for geographic "
        "dependence and specification(c) for geographic specification. Use 1.0 for an explicit "
        "geographic anchor, 0.5 for a vague geographic anchor, and 0.0 for no anchor. Use 1.0 "
        "for claims whose truth is highly location dependent, 0.8 for claims that are likely "
        "jurisdiction-sensitive, and 0.0 for location-invariant claims. Return only valid JSON "
        "with keys: dependence, specification."
        + _FEWSHOT_EXAMPLES
    ),
    # v2: paragraph restructure + few-shot examples.
    (
        "Your task is to score geographic underspecification for a factual claim. You'll get the "
        "claim itself plus some heuristic signals. Produce two numbers between 0 and 1: "
        "specification(c), how geographically specific/anchored the claim already is, and "
        "dependence(c), how much the claim's truth actually depends on geography. For "
        "specification: score 1.0 if there's an explicit geographic anchor (a named place), 0.5 "
        "if the anchor is only vague (e.g. 'some countries'), and 0.0 if there's no geographic "
        "anchor at all. For dependence: score 1.0 if the claim's truth is highly "
        "location-dependent, 0.8 if it's likely jurisdiction-sensitive (e.g. laws, policy), and "
        "0.0 if the claim is location-invariant. Return only valid JSON with the keys dependence "
        "and specification."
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
            label="geographic_underspecification_gemma",
            attempts=attempts,
            retry_sleep_s=retry_sleep_s,
        )
        d_geo = clamp01(parse_float_key(content, "dependence") or 0.0)
        m_geo = clamp01(parse_float_key(content, "specification") or 0.0)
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
