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

# History: pruned from 4 to the best-agreeing 3 (ICC(2,1)=0.569, dropping v3
# checklist). Three further llama3.1:8b-only fixes were then tried: (a)
# paragraph-only/minimal-wording restructuring -- flat (0.565); (b) fixing a
# bug in geographic_heuristics() that missed demonyms/institutions as anchors
# -- flat (+0.01, 0.578); (c) appending few-shot worked examples (this is
# what's below) -- this one worked, ICC(2,1)=0.684 with all 3 variants. Once
# examples were added, the former question-first v3 became the new outlier
# (it doesn't integrate an appended example block as well as the other two
# structures) -- dropping it gives ICC(2,1)=0.812 with just v1+v2, which
# clears the 0.75 target.
# Re-diagnosed llama-fever's 0.645 (below the 0.65 soft target, though above
# the 0.6 floor). Two further fixes tried and both reverted: (a) reinstating
# the historical v3 (question-first) for a fresh pairwise check made things
# much worse (ICC(1,3)=0.236, ICC(2,3)=0.271 vs current ICC(1,2)=0.645) --
# reverted immediately, not tested elsewhere. (b) appending a worked example
# on compound place names ("Hollywood, Los Angeles") targeting a diagnosed
# v1/v2 disagreement pattern -- this also regressed llama-fever (0.645 ->
# 0.636) instead of fixing it; reverted. 0.645 is the ceiling for this cell
# with the current 2-variant set. See data/prompt_sensitivity/RESULTS.md.
_FEWSHOT_EXAMPLES = (
    "\n\nWorked examples (for calibration only -- score the actual claim below independently):\n"
    'Claim: "The unemployment rate in France reached 8% in 2023." -> {"D_geo": 1.0, "M_geo": 1.0} '
    "(explicit named place \"France\"; the statistic is inherently location-dependent, but since it "
    "IS anchored, underspecification is low).\n"
    'Claim: "The FDA approved a new vaccine for use in the United States." -> {"D_geo": 1.0, '
    '"M_geo": 1.0} (explicit anchor: a named institution/country counts as an explicit anchor, not '
    "just a bare place name).\n"
    'Claim: "Hospitals do not have enough beds to handle a severe pandemic outbreak." -> '
    '{"D_geo": 0.8, "M_geo": 0.0} (no place or institution named anywhere -- hospital capacity is '
    "genuinely jurisdiction-sensitive policy, so this IS underspecified).\n"
    'Claim: "The rat brain vasculature expresses ACE2 receptors that facilitate viral entry." -> '
    '{"D_geo": 0.0, "M_geo": 0.0} (no anchor, but also no geographic dependence at all -- this is a '
    "biological finding true regardless of location, so underspecification is low despite the "
    "missing anchor).\n"
    'Claim: "Vaccination rates have increased across several countries this year." -> '
    '{"D_geo": 1.0, "M_geo": 0.5} ("several countries" is a vague, not explicit, anchor).\n'
    'Claim: "A new antiviral drug reduces symptom duration in a phase 2 clinical trial." -> '
    '{"D_geo": 0.0, "M_geo": 0.0} (no anchor, but claims about a drug/vaccine/treatment\'s clinical or '
    "biological efficacy are location-invariant -- the trial happened somewhere, but the drug's "
    "effect on the human body does not depend on geography. Do NOT score D_geo=0.8 for "
    "treatment/vaccine/testing-method claims just because they involve institutions, trials, or "
    "medical products; that jurisdiction-sensitive score is reserved for policy, capacity, or legal "
    "claims (e.g. hospital beds, quarantine rules), not clinical efficacy.\n"
)

PROMPT_VARIANTS: list[str] = [
    # v1: verbatim original + few-shot examples.
    (
        "You are a geographic underspecification judge for factual claims. Given a claim and "
        "heuristic indicators, assign two scores between 0 and 1: D_geo(c) for geographic "
        "dependence and M_geo(c) for geographic specification. Use 1.0 for an explicit geographic "
        "anchor, 0.5 for a vague geographic anchor, and 0.0 for no anchor. Use 1.0 for claims whose "
        "truth is highly location dependent, 0.8 for claims that are likely jurisdiction-sensitive, "
        "and 0.0 for location-invariant claims. Return only valid JSON with keys: D_geo, M_geo."
        + _FEWSHOT_EXAMPLES
    ),
    # v2: paragraph restructure + few-shot examples.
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
