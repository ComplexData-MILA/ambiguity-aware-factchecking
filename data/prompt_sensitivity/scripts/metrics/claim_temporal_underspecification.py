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
#
# Note on methodology: earlier smoke tests of several additions here (a 6th
# worked example, a plain instructional sentence, appended to SYSTEM_MESSAGE
# or the fewshot block, in various positions) all looked like they caused a
# total collapse to uniform high scores on a 2-claim smoke test -- that
# smoke test was flawed (those 2 claims happen to score 1.0 regardless of
# the prompt, so it could never show a difference). Retested with better
# probe claims (a 0.0-baseline claim + a claim with real baseline spread),
# one candidate (appending a calibration sentence to SYSTEM_MESSAGE) passed
# the improved smoke test and was tried as a full run: CovidFact improved
# 0.707->0.803, but FEVER regressed 0.576->0.163 -- reverted. Still open.
# See data/prompt_sensitivity/RESULTS.md.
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

# History: pruned from 4 to the best-agreeing 3 (ICC(2,1)=0.549, dropping v4
# question-first), then to few-shot examples (ICC(2,1)=0.707 with all 3).
# Cross-dataset check on FEVER (see RESULTS.md) found v2 (paragraph) is a
# clear outlier there specifically -- pairwise ICC(1,3)=0.87 vs
# ICC(1,2)=0.48/ICC(2,3)=0.41 -- while on CovidFact all 3 pairwise ICCs are
# similar (~0.70-0.71), so v2 costs almost nothing there. Dropping v2: 0.707
# -> 0.705 on CovidFact (negligible), 0.576 -> 0.872 on FEVER (large win).
# Kept: v1 (verbatim original) + v3 (checklist), renumbered v1/v2.
_FEWSHOT_EXAMPLES = (
    "\n\nWorked examples (for calibration only -- score the actual claim below independently):\n"
    'Claim: "Unemployment in the US reached 14.7% in April 2020." -> {"D_time": 1.0, "M_time": 1.0} '
    "(explicit date \"April 2020\"; the statistic changes over time, but since it IS anchored, "
    "underspecification is low).\n"
    'Claim: "The president is popular." -> {"D_time": 1.0, "M_time": 0.0} (no date/time reference '
    "anywhere -- approval ratings genuinely change over time, so this IS underspecified).\n"
    'Claim: "Water boils at 100 degrees Celsius at sea level." -> {"D_time": 0.0, "M_time": 0.0} '
    "(no anchor, but also no temporal dependence at all -- a physical constant true at any time, so "
    "underspecification is low despite the missing anchor).\n"
    'Claim: "Cases have recently increased." -> {"D_time": 1.0, "M_time": 0.5} ("recently" is a '
    "vague, not explicit, anchor).\n"
    'Claim: "SARS-CoV-2 entry factors are expressed in rat brain vasculature." -> {"D_time": 0.0, '
    '"M_time": 0.0} (no anchor, but a biological finding true regardless of when it is observed, so '
    "underspecification is low).\n"
    'Claim: "Niclosamide inhibits SARS-CoV-2 entry by blocking internalization through a '
    'pH-dependent endocytic pathway." -> {"D_time": 0.0, "M_time": 0.0} (a claim about a molecule\'s '
    "mechanism of action -- how a drug or protein interacts with a virus at the biochemical level -- "
    "describes a fixed causal/structural fact, not something that changes over time. This holds even "
    "when the wording sounds like a study finding (\"displays,\" \"targets,\" \"hijacks,\" \"blocks\"); "
    "score D_time=0.0 for mechanism-of-action claims regardless of phrasing).\n"
)

PROMPT_VARIANTS: list[str] = [
    # v1: verbatim original + few-shot examples.
    (
        "You are a temporal underspecification judge for factual claims. Given a claim and "
        "heuristic indicators, assign two scores between 0 and 1: D_time(c) for temporal "
        "dependence and M_time(c) for temporal specification. Use 1.0 for an explicit temporal "
        "anchor, 0.5 for a vague temporal anchor, and 0.0 for no anchor. Use 1.0 for claims whose "
        "truth is highly time dependent, 0.8 for claims that are likely time sensitive, and 0.0 "
        "for time-invariant claims. Return only valid JSON with keys: D_time, M_time."
        + _FEWSHOT_EXAMPLES
    ),
    # v2 (was v3): checklist style + few-shot examples.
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
