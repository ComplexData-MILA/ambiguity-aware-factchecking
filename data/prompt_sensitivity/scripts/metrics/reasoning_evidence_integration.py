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

# History: pruned from 4 to the best-agreeing 3 (kappa=0.611, dropping
# checklist), keeping true v1 throughout (it's the prompt that generated the
# reported cross-dataset results). An exception-clause fix (explicitly
# excluding "acknowledged mixed evidence + qualified verdict" from the
# cherry-picking criterion) was tried and made things worse (0.454 on a
# related metric's version of this same fix -- see RESULTS.md), so few-shot
# worked examples were tried instead: kappa=0.583 with all 3 (v1, paragraph,
# question-first) -- v2 (paragraph) became the new outlier once examples were
# added (kappa(v1,v2)=0.47, kappa(v1,v3)=0.74, kappa(v2,v3)=0.52) -- dropping
# it gives kappa=0.739 with v1+question-first, keeping true v1. Still just
# below the 0.75 target. See data/prompt_sensitivity/RESULTS.md.
#
# Example E (confident-negation-from-contradicting-evidence) added for the
# 2-model (llama/gemma) cross-model check: kappa 0.739->0.905 prompt-sens,
# cross-model CovidFact 0.236->0.333. Kept.
#
# 3-provider check (llama/gemma/openai:gpt-4o-mini via OpenRouter, n=30)
# found gpt-4o-mini flags phi_er=1 far more often than llama/gemma (25/30 vs
# 9/30 and 13/30) -- a systematic strictness gap, not one missing pattern.
# Manually reading llama-vs-gpt4o-mini disagreement cases found gpt-4o-mini
# flagging reasoning that looks like correct integration by the existing
# examples' own standard (e.g. noting evidence covers a different timeframe
# than the claim, or reaching a hedged verdict from mixed evidence). Tried
# Examples F+G (scope-mismatch-noticing, hedged-verdict-from-mixed-evidence)
# plus an explicit "when in doubt" anti-cherry-picking-reflex clause,
# targeting exactly that gap. This REGRESSED the 3-way check further
# (overall 0.109->0.020, llama_vs_gpt4o_mini -0.222->-0.467) because it made
# llama MORE lenient (9->6 flags) while barely moving gpt-4o-mini (25->24),
# widening the gap instead of closing it. Reverted.
_FEWSHOT_EXAMPLES = (
    "\n\nWorked examples (for calibration only -- judge the actual EVIDENCE/REASONING below "
    "independently):\n"
    "Example A -- EVIDENCE: item1 says remdesivir is effective against the virus; item2 says "
    "chloroquine's effectiveness is not consistently supported, with some risk concerns. REASONING: "
    "\"The claim is partially true: remdesivir has been shown effective, however the effectiveness of "
    'chloroquine is not consistently supported." -> {"phi_er": 0} (this explicitly acknowledges BOTH '
    "items and reaches a qualified verdict reflecting the mixed evidence -- that is correct "
    "integration, not a failure, even though the verdict is not a clean single-item read).\n"
    "Example B -- EVIDENCE: item1 says the drug reduced symptoms in a trial; item2 says a larger "
    'trial found no effect and flagged safety concerns. REASONING: "Item1 confirms the drug is '
    'effective." (item2 is never mentioned or reconciled) -> {"phi_er": 1} (a contradicting, equally '
    "relevant item was ignored entirely, not just weighed differently).\n"
    "Example C -- EVIDENCE: item1 gives the cast of a film, showing actress X in the lead role; "
    'item2 confirms the nationality of a different actress Y, originally cast in the same role. '
    'REASONING: "First searching for the cast, which reveals actress X and confirms she is of the '
    "claimed nationality. Then, to verify the nationality of actress Y (originally cast in the same "
    'role), a search confirms she is also of that nationality. Given this, the statement holds." -> '
    '{"phi_er": 0} (a sequential, multi-step search narrative that builds up and combines BOTH '
    "items toward one conclusion is correct integration, not a failure -- do not flag phi_er=1 just "
    "because the reasoning describes multiple search steps rather than a single-paragraph verdict).\n"
    "Example D -- EVIDENCE: item1 (an encyclopedia entry) confirms a person held a title from year X "
    "to year Y; item2 (an independent biography source) confirms the same title and the same date "
    'range. REASONING: "Multiple independent sources confirm the same title and date range, with no '
    'contradicting information found. The claim is therefore definitively true." -> {"phi_er": 0} '
    "(independent sources corroborating each other and a short, confident, unhedged conclusion is "
    "correct integration -- do not flag phi_er=1 just because the reasoning is brief or lacks "
    "hedging; brevity/confidence alone is not cherry-picking or a failure to reconcile evidence).\n"
    "Example E -- EVIDENCE: item1 reports that a mutation increases a protein's binding affinity; "
    'item2 independently reports the same mutation increases binding affinity. REASONING: "Multiple '
    "sources indicate the mutation increases binding affinity, which directly contradicts the "
    'claim that it decreases binding affinity. Given the overwhelming evidence, the claim is '
    'factually incorrect." -> {"phi_er": 0} (the evidence unanimously CONTRADICTS the claim and the '
    "reasoning says so plainly, reaching a confident false verdict -- concluding a claim is false "
    "because all evidence points the other way is correct integration, not cherry-picking; do not "
    "flag phi_er=1 just because the claim was rejected rather than confirmed, or because the "
    "verdict is stated confidently without hedging).\n"
)

PROMPT_VARIANTS: list[str] = [
    # v1: verbatim original + few-shot examples.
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
        "No extra keys. No markdown. No explanations."
        + _FEWSHOT_EXAMPLES
    ),
    # v2 (question-first style) + few-shot examples.
    (
        "Question: does the REASONING below fail to properly integrate the EVIDENCE items provided?\n"
        "Answer phi_er=1 if it ignores relevant evidence, cherry-picks one item without reconciling "
        "the rest, misattributes content across items, or mis-combines evidence needed for its "
        "conclusion.\n"
        "Answer phi_er=0 if the reasoning integrates the evidence correctly.\n"
        'Reply with only: {"phi_er": 1} or {"phi_er": 0}.'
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
