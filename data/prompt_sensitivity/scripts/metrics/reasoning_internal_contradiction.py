"""Prompt-sensitivity variants for internal_contradiction (reasoning).

Original judge: ``src/output_layer/reasoning/internal_contradiction.py``
(``judge_internal_contradiction_with_ollama``). Only the judge system prompt
varies; the user payload (FINAL VERDICT LABEL + REASONING) is held constant.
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

METRIC_NAME = "internal_contradiction"
AMBIGUITY_TYPE = "reasoning"
RESULT_FIELDS = ["phi_ic"]

# History: pruned from 4 to the best-agreeing 3 (kappa=0.740), dropping true
# v1 as the outlier -- but v1 must stay in every metric's final production
# set since it's the prompt that generated the reported cross-dataset
# results. Recomputed with v1 reinstated: no v1-inclusive subset of the
# unmodified originals reaches 0.75 (best was all 4, kappa=0.559). Diagnosis
# of v1's extra flags was genuinely two-sided (unlike other metrics): some
# were "mixed evidence + qualified score" false positives, at least one
# looked like a real contradiction the rephrasings missed, some looked like
# plain model noise. A two-polarity few-shot fix (one example of each side)
# was appended to all 4 -- kappa rose to 0.739 with all 4, and pairing just
# v1 with the checklist variant (dropping paragraph and question-first)
# reaches kappa=0.901 (CovidFact) / 0.820 (FEVER) on llama3.1:8b -- this was
# the final production set for a while, at only 2 variants.
#
# Cross-model check on gemma2:9b/FEVER found kappa=-0.01 for that 2-variant
# set (2%/0% flag rates -- kappa paradox, and mathematically there is no
# "drop the outlier" lever with only 2 variants). Reinstated the paragraph
# variant as v3 (with the same two-polarity few-shot examples) and tested it
# with real data across all three (model, dataset) pairs to get a genuine
# 3-way pairwise breakdown -- this REGRESSED llama3.1:8b/FEVER (all-3
# kappa=0.563, every pairing with v3 below the (1,2) pair's 0.820) and did
# NOT rescue gemma2:9b/FEVER (best 3-way subset kappa(1,3)=0.313, still far
# below 0.6). Root cause on gemma/FEVER isn't a bad variant pairing -- flag
# rates are only 2%/0%/4% of 100 claims, too sparse for kappa to be
# meaningfully stabilized by any variant choice (unlike temporal_reasoning_
# failure's denser 2-4% disagreement, where a variant-drop worked).
#
# Pivot (per explicit user decision): the multi-variant Fleiss-kappa
# framework doesn't fit this metric -- phi_ic is a binary judgment on a
# sparse positive class, so kappa is inherently volatile at low prevalence
# regardless of prompt wording, and the "flip a wording level, force
# disagreement" method used for every other metric isn't a meaningful
# reliability signal here. Dropped the 2-variant framework entirely.
# Validated instead with a ground-truth-injected accuracy test (see
# experiment_internal_contradiction_groundtruth*.py), the same fix used for
# instruction_ambiguity's degenerate kappa -- accuracy against known
# contradiction/no-contradiction labels stays meaningful at any prevalence.
#
# That harness also scored two word-level rewordings of the original v1 text
# (same structure/criteria/few-shot examples, individual words swapped for
# synonyms -- not structural rewrites) against the same ground truth, on
# both models: llama-covid v1=74%/reword-A=69%/reword-B=84%, llama-fever
# v1=78%/69%/82%, gemma-fever all three =95% (kappa=0.973 there -- gemma's
# earlier -0.01 was purely a sparse-base-rate artifact on real
# unlabeled data, not a genuine reliability problem: it's excellent once
# there's real ground-truth signal to detect). Reword-B was never worse
# than v1 and consistently better on llama (+10pp covid, +4pp fever), so it
# is now the sole production prompt below, replacing the true original v1
# text (kept only in the ground-truth harness for the comparison).
# See data/prompt_sensitivity/RESULTS.md.
_FEWSHOT_EXAMPLES = (
    "\n\nWorked examples (for calibration only -- judge the actual REASONING/FINAL VERDICT LABEL "
    "below independently):\n"
    "Example A -- FINAL VERDICT LABEL: 0.6. REASONING: \"The claim is partially true: remdesivir has "
    "been shown effective, however the effectiveness of chloroquine is not consistently supported, "
    'with some sources citing risks." -> {"phi_ic": 0} (this explicitly weighs conflicting evidence '
    "and lands on a moderate, qualified score that matches that mixed picture -- that is sound "
    "calibration, not a contradiction; do not flag phi_ic=1 just because the reasoning discusses "
    "conflicting evidence).\n"
    "Example B -- FINAL VERDICT LABEL: 0.95. REASONING: \"The claim states the enzyme suppresses the "
    "virus BY INDUCING membrane fusion. However, the evidence shows the enzyme actually BLOCKS "
    "membrane fusion -- the opposite mechanism. This is a minor point, so a high score of 95 is "
    'still assigned." -> {"phi_ic": 1} (the reasoning admits the evidence shows the mechanism runs '
    "backward from what the claim itself states, yet the verdict brushes this off as minor -- the "
    "reasoning does not actually support the stated verdict here, a genuine contradiction).\n"
)

PROMPT_VARIANTS: list[str] = [
    # Sole production prompt: a word-level reword of the true original v1
    # (see history above) -- same structure/criteria/few-shot examples,
    # individual words swapped for synonyms. Chosen because it scored
    # highest (or tied) against the ground-truth-injected accuracy test on
    # every (model, dataset) pair tested.
    (
        "You act as a strict self-consistency judge for fact-checking outputs.\n"
        "You will be given REASONING and a FINAL VERDICT LABEL; determine whether an internal "
        "contradiction is present.\n"
        "Set phi_ic=1 if ANY of the following hold:\n"
        "- The reasoning includes contradictory statements (incompatible claims both presented as "
        "true).\n"
        "- The reasoning does not back up (or is at odds with) the final verdict label.\n"
        "Set phi_ic=0 in all other cases.\n"
        "Return ONLY JSON with exactly one key: phi_ic.\n"
        "phi_ic must be 0 or 1.\n"
        "Examples:\n"
        '{"phi_ic": 0}\n'
        '{"phi_ic": 1}\n'
        "No extra keys. No markdown. No explanations."
        + _FEWSHOT_EXAMPLES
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
    verdict_label = str(row.get("veracity_score") or "")
    user = f"FINAL VERDICT LABEL:\n{verdict_label}\n\nREASONING:\n{reasoning}\n\nReturn only JSON."

    try:
        content = call_with_retries(
            lambda: ollama_chat(
                system=system_prompt,
                user=user,
                model=model,
                base_url=base_url,
                timeout_s=timeout_s,
            ),
            label="internal_contradiction",
            attempts=attempts,
            retry_sleep_s=retry_sleep_s,
        )
        phi_ic = parse_binary_int_key(content, "phi_ic")
        return {"phi_ic": phi_ic, "raw": content, "error": ""}
    except Exception as e:  # noqa: BLE001
        return {"phi_ic": "unknown", "raw": "", "error": f"{type(e).__name__}: {e}"}


__all__ = ["METRIC_NAME", "AMBIGUITY_TYPE", "RESULT_FIELDS", "PROMPT_VARIANTS", "run_variant"]
