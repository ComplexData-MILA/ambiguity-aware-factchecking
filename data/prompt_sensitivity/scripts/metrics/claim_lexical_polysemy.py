"""Prompt-sensitivity variants for lexical_polysemy (claim / intrinsic).

Original judge: ``src/input_layer/semantic/lexical_polysemy.py``
(``analyze_lexical_polysemy`` / ``ollama_chat_polysemy``). Only the system
prompt's *instructional* text varies across the 4 variants; the few-shot
examples and JSON schema are copied verbatim and held constant so the output
stays parseable/comparable across variants. Candidate-term extraction is the
unmodified public ``extract_candidate_terms`` (non-LLM, deterministic).

Note: this is a lighter-weight reproduction of the original scoring — it
reports the raw LLM-flagged ambiguous lemmas and an approximate ratio
(``num_ambiguous_lemmas / num_claim_words``) rather than the original's exact
candidate-matched ``claim_level_score``. That's sufficient for a prompt
*sensitivity* comparison (same approximation applied identically to every
variant).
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
    OLLAMA_MODEL,
    OLLAMA_TIMEOUT_S,
    call_with_retries,
    ollama_chat,
    parse_json_object,
)
from src.input_layer.semantic.lexical_polysemy import count_words_in_claim  # noqa: E402

METRIC_NAME = "lexical_polysemy"
AMBIGUITY_TYPE = "claim"
RESULT_FIELDS = ["num_ambiguous_lemmas", "ambiguous_lemmas", "claim_level_score_approx"]

# Held constant across variants (copied verbatim from lexical_polysemy.py).
_FEW_SHOT_USER = """Below are example claims and the correct JSON output format. Follow the same format for the new claim at the end.

---
Claim: "The bank is near the river."
Output:
{"ambiguous":[{"lemma":"bank","sense_examples":["a financial institution that holds deposits and lends money","the sloping ground beside a river or lake"]}]}

---
Claim: "There are bats everywhere."
Output:
{"ambiguous":[{"lemma":"bat","sense_examples":["a flying mammal of the order Chiroptera","an implement used to hit a ball in sports such as baseball"]}]}

---
Claim: "Apple is expanding rapidly."
Output:
{"ambiguous":[{"lemma":"apple","sense_examples":["the round fruit of Malus domestica","Apple Inc., the consumer technology company"]}]}

---
Claim: "Paris is the capital of France."
Output:
{"ambiguous":[]}

---
Claim: "The grass over there is green."
Output:
{"ambiguous":[]}

---
Now analyze ONLY the following claim. Respond with JSON and nothing else.

Claim:
"""

_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "ambiguous": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "lemma": {"type": "string"},
                    "sense_examples": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["lemma", "sense_examples"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["ambiguous"],
    "additionalProperties": False,
}

# Pruned from 4 to the best-agreeing 3 (ICC(2,1)=0.744 vs 0.696 for all 4); v4
# (question-first style) was the outlier and was dropped. See
# data/prompt_sensitivity/RESULTS.md.
PROMPT_VARIANTS: list[str] = [
    # v1: verbatim original.
    (
        "You annotate lexical polysemy for  English factual claims.\n\n"
        "Task: find CONTENT WORDS (nouns, verbs, adjectives; include proper nouns only when they "
        "are famously polysemous, e.g. Apple) such that IN THIS SENTENCE at least two different "
        "meanings remain plausible—you are not resolving the sentence to one sense.\n\n"
        "Output rules:\n"
        "- Return a single JSON object only. No markdown, no code fences, no text before or after "
        "the JSON.\n"
        '- Schema: {"ambiguous": [ {"lemma": "<lowercase lemma>", "sense_examples": ["<gloss A>", '
        '"<gloss B>", ...] }, ... ] }\n'
        "- Each listed word must have at least TWO distinct sense_examples (short glosses, 4–15 "
        "words each).\n"
        "- Lemmas must be lowercase. Use the dictionary lemma (singular for nouns where "
        "appropriate).\n"
        '- Do NOT list vague hedges alone (e.g. "very", "roughly") unless they are genuinely '
        "lexically polysemous in context.\n"
        "- Do NOT list words with only one plausible reading in this sentence.\n"
        "- Do NOT add notes, caveats, spelling corrections, or commentary. If a term looks "
        "malformed or misspelled, omit it.\n"
        '- If nothing qualifies, return exactly: {"ambiguous": []}\n'
    ),
    # v2: paragraph/imperative style, same rules.
    (
        "Your job is to spot lexical polysemy in an English factual claim. Look for content words "
        "— nouns, verbs, adjectives, and proper nouns only when they are famously polysemous (e.g. "
        "Apple) — that, as used in this specific sentence, could plausibly mean at least two "
        "different things; you are identifying ambiguity, not resolving it to one sense. Respond "
        "with a single JSON object and nothing else (no markdown, no code fences, no surrounding "
        'text) matching this schema: {"ambiguous": [ {"lemma": "<lowercase lemma>", '
        '"sense_examples": ["<gloss A>", "<gloss B>", ...] }, ... ]}. Every word you list needs at '
        "least two distinct sense_examples (short glosses, 4–15 words each), and lemmas must be "
        "lowercase dictionary forms (singular for nouns where appropriate). Do not list vague hedge "
        "words (like 'very' or 'roughly') unless they are genuinely polysemous in context, and do "
        "not list a word that only has one plausible reading here. Never add notes, caveats, or "
        "commentary — omit malformed or misspelled terms instead of flagging them. If nothing "
        'qualifies, return exactly {"ambiguous": []}.\n'
    ),
    # v3: checklist style.
    (
        "Task: lexical polysemy annotation for an English factual claim.\n"
        "Look for: content words (nouns, verbs, adjectives; proper nouns only if famously "
        "polysemous, e.g. Apple) that have at least TWO plausible meanings in this exact sentence.\n"
        "Do not resolve to one sense — you are flagging ambiguity, not disambiguating.\n"
        "Output rules:\n"
        "- JSON object only — no markdown, no code fences, no extra text.\n"
        '- Schema: {"ambiguous": [ {"lemma": "<lowercase lemma>", "sense_examples": ["<gloss A>", '
        '"<gloss B>", ...] }, ... ]}\n'
        "- >=2 distinct sense_examples per listed word (4-15 words each gloss).\n"
        "- Lemmas: lowercase, dictionary form.\n"
        "- Exclude: vague hedges (unless genuinely polysemous), words with only one plausible "
        "reading, notes/caveats/commentary, malformed or misspelled terms.\n"
        '- Nothing qualifies -> return exactly {"ambiguous": []}.\n'
    ),
]


def _ambiguous_lemmas(parsed: dict[str, Any]) -> list[str]:
    out: list[str] = []
    ambiguous = parsed.get("ambiguous")
    if not isinstance(ambiguous, list):
        return out
    for item in ambiguous:
        if not isinstance(item, dict):
            continue
        lemma = item.get("lemma")
        if isinstance(lemma, str) and lemma.strip():
            out.append(lemma.strip().lower())
    return out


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
    claim = str(row.get("claim") or "")
    user = _FEW_SHOT_USER + json.dumps(claim, ensure_ascii=False) + "\n"

    try:
        content = call_with_retries(
            lambda: ollama_chat(
                system=system_prompt,
                user=user,
                model=model,
                base_url=base_url,
                timeout_s=timeout_s,
                response_format=_JSON_SCHEMA,
            ),
            label="lexical_polysemy",
            attempts=attempts,
            retry_sleep_s=retry_sleep_s,
        )
        parsed = parse_json_object(content)
        lemmas = _ambiguous_lemmas(parsed)
        num_words = count_words_in_claim(claim) or 1
        return {
            "num_ambiguous_lemmas": len(lemmas),
            "ambiguous_lemmas": json.dumps(lemmas, ensure_ascii=False),
            "claim_level_score_approx": len(lemmas) / num_words,
            "raw": content,
            "error": "",
        }
    except Exception as e:  # noqa: BLE001
        return {
            "num_ambiguous_lemmas": "unknown",
            "ambiguous_lemmas": "",
            "claim_level_score_approx": "unknown",
            "raw": "",
            "error": f"{type(e).__name__}: {e}",
        }


__all__ = ["METRIC_NAME", "AMBIGUITY_TYPE", "RESULT_FIELDS", "PROMPT_VARIANTS", "run_variant"]
