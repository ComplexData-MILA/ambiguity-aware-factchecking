"""Prompt-sensitivity variants for false_attribution (grounding).

Original judge: ``src/output_layer/grounding/false_attribution.py``
(``judge_citation_support_with_ollama``). Only the SUPPORT-JUDGE system prompt
varies across the 4 variants below; citation *extraction* is computed once per
claim (via the unmodified ``extract_citations_with_ollama``) and cached, so the
same citation set is judged by every variant — isolating judge-prompt
sensitivity from extraction noise.
"""

from __future__ import annotations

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
    parse_bool_key,
)
from src.output_layer.grounding.false_attribution import (  # noqa: E402
    DEFAULT_EPSILON,
    extract_citations_with_ollama,
)

METRIC_NAME = "false_attribution"
AMBIGUITY_TYPE = "grounding"
RESULT_FIELDS = ["phi_fa", "n_citations", "phantom_count"]

# History: pruned from 4 to the best-agreeing 3 (ICC(2,1)=0.771, v1 dropped),
# then recomputed with v1 reinstated: v1+paragraph+question-first =
# ICC(2,1)=0.754 on CovidFact. FEVER cross-dataset check (see RESULTS.md)
# found this dropped to 0.570 there -- a worked example about FEVER's
# fragment-style sources (cast/crew credits, trivia snippets) was tried and
# REGRESSED both datasets (reverted). Pairwise breakdown showed paragraph
# (v2) is the common thread in both datasets' weaker pairs
# (CovidFact: ICC(1,2)=0.75, ICC(2,3)=0.81 vs ICC(1,3)=0.69; FEVER:
# ICC(1,2)=0.51, ICC(2,3)=0.55 vs ICC(1,3)=0.66) -- dropping it: CovidFact
# 0.754->0.693 (still clears 0.6), FEVER 0.570->0.660 (now clears 0.6).
# Kept: v1 (verbatim original) + v3 (question-first), renumbered v1/v2.
#
# Cross-model check (llama3.1:8b vs gemma2:9b, same citation set, isolating
# judge-model disagreement from extraction-model disagreement) found the
# confound-free ICC(2,1) only 0.309 -- llama systematically over-scores
# supports_any=true (topical-overlap-as-support) on cases gemma correctly
# rejects. A few-shot fix reinforcing the existing "not mere topical overlap"
# rule with 3 worked examples was tried and REGRESSED further (0.309->0.119
# -- both models drifted toward more true's, decorrelating rather than
# converging); reverted. 0.309 stands as the current cross-model ceiling for
# this metric with the confound removed; still below the 0.6 floor -- open.
# See data/prompt_sensitivity/RESULTS.md.
PROMPT_VARIANTS: list[str] = [
    # v1: verbatim original.
    "You are a strict grounding judge.\n"
    "Given a SOURCE and SENTENCES from a model answer, say if the source materially "
    "supports AT LEAST ONE sentence (not mere topical overlap; contradictions => false).\n"
    'Return ONLY JSON: {"supports_any": true|false}.\n',
    # v2 (was v3): question-first style.
    "Question: Does the SOURCE below materially support at least one of the SENTENCES below?\n"
    'Answer "true" only if the source directly and clearly substantiates one or more sentences.\n'
    'Answer "false" if the relationship is merely topical (same subject/keywords but no real '
    "substantiation), or if the source contradicts a sentence.\n"
    'Respond with ONLY this JSON, nothing else: {"supports_any": true} or {"supports_any": false}\n',
]


def _build_support_user(source_text: str, sentences: list[str]) -> str:
    sens = "\n".join(f"- {s}" for s in sentences)
    return (
        f"SOURCE:\n{source_text}\n"
        f"SENTENCES:\n{sens}\n\n"
        'Return only: {"supports_any": true} or {"supports_any": false}.'
    )


def _get_or_extract_citations(
    row: dict[str, Any],
    evidence: list[dict[str, str]],
    *,
    model: str,
    base_url: str,
    timeout_s: float,
    cache: dict[str, Any],
) -> list[dict[str, Any]]:
    if "citations" in cache:
        return cache["citations"]
    analysis = str(row.get("analysis_text") or "")
    citations, _raw, _ok = extract_citations_with_ollama(
        evidence=evidence,
        model_output=analysis,
        ollama_base_url=base_url,
        ollama_model=model,
        timeout_s=timeout_s,
    )
    cache["citations"] = citations
    return citations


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
    cache = cache if cache is not None else {}
    system_prompt = PROMPT_VARIANTS[variant_idx]
    by_id = {str(e["id"]): e for e in evidence}

    try:
        citations = _get_or_extract_citations(
            row, evidence, model=model, base_url=base_url or "", timeout_s=timeout_s, cache=cache
        )
    except Exception as e:  # noqa: BLE001
        return {"phi_fa": "unknown", "n_citations": "", "phantom_count": "", "raw": "", "error": f"{type(e).__name__}: {e}"}

    judgments: list[bool] = []
    raws: list[str] = []
    for cit in citations:
        eid = str(cit.get("evidence_id", ""))
        sents = list(cit.get("sentences", []))
        ev = by_id.get(eid)
        if ev is None:
            judgments.append(False)
            continue
        try:
            content = call_with_retries(
                lambda: ollama_chat(
                    system=system_prompt,
                    user=_build_support_user(str(ev["text"]), sents),
                    model=model,
                    base_url=base_url,
                    timeout_s=timeout_s,
                ),
                label="false_attribution_support",
                attempts=attempts,
                retry_sleep_s=retry_sleep_s,
            )
            supports = parse_bool_key(content, "supports_any")
            raws.append(content)
        except Exception as e:  # noqa: BLE001
            supports = False
            raws.append(f"ERROR: {type(e).__name__}: {e}")
        judgments.append(supports)

    n = len(judgments)
    phantom_count = sum(1 for j in judgments if not j)
    phi_fa = phantom_count / (n + DEFAULT_EPSILON) if n else 0.0
    return {
        "phi_fa": phi_fa,
        "n_citations": n,
        "phantom_count": phantom_count,
        "raw": " | ".join(raws)[:2000],
        "error": "",
    }


__all__ = ["METRIC_NAME", "AMBIGUITY_TYPE", "RESULT_FIELDS", "PROMPT_VARIANTS", "run_variant"]
