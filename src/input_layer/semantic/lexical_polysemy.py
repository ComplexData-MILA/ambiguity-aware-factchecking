"""
Lexical / polysemy ambiguity (LLM-only).

Pipeline:
1. **Candidates**: content words via spaCy (preferred) or regex + stopword filter.
2. **LLM**: Ollama ``/api/chat`` returns JSON listing polysemous lemmas and sense glosses (few-shot prompt).
3. **Align**: match each LLM lemma to at most one candidate (lemma / surface form).
4. **Score**: ``claim_level_score = (# polysemous hits among candidates) / (# words in claim)``.

"""

import json
import logging
import re
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Literal

_WORD_RE = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?")

logger = logging.getLogger(__name__)

OLLAMA_BASE_URL = "http://localhost:11434"
OLLAMA_MODEL = "llama3.1:8b"
OLLAMA_TIMEOUT_S = 120.0
OLLAMA_NUM_PREDICT = 512


def words_in_text(text: str) -> list[str]:
    """Extract consecutive alphabetic words (simple contractions supported)."""

    return [m.group(0) for m in _WORD_RE.finditer(text)]


def count_words_in_claim(text: str) -> int:
    return len(words_in_text(text))


def lexical_polysemy_count_to_level(num_ambiguous_words: int) -> str:
    """0 -> low, 1 -> medium, 2+ -> high."""

    n = int(num_ambiguous_words)
    if n <= 0:
        return "low"
    if n == 1:
        return "medium"
    return "high"


CandidateTermDict = dict[str, Any]
SenseCandidateDict = dict[str, Any]
AmbiguousTermResultDict = dict[str, Any]
LexicalAmbiguityResultDict = dict[str, Any]
PosTag = Literal["NOUN", "PROPN", "VERB", "ADJ", "CONTENT"]




def make_candidate_term(
    *,
    term: str,
    lemma: str,
    pos: PosTag,
    char_span: tuple[int, int] | None,
) -> CandidateTermDict:
    return {"term": term, "lemma": lemma, "pos": pos, "char_span": char_span}


def _strip_json_fence(text: str) -> str:
    """Remove optional ```json ... ``` wrappers some models emit despite instructions."""

    t = text.strip()
    if t.startswith("```"):
        t = re.sub(r"^```(?:json)?\s*", "", t, flags=re.IGNORECASE)
        t = re.sub(r"\s*```\s*$", "", t)
    return t.strip()


def _text_preview(text: str | None, *, max_len: int = 240) -> str | None:
    if text is None:
        return None
    preview = text.replace("\n", "\\n").replace("\r", "\\r").strip()
    if len(preview) > max_len:
        preview = preview[: max_len - 3] + "..."
    return preview or None


def _sanitize_json_text(text: str) -> str:
    return text.replace("\ufeff", "").replace("\x00", "").strip()


def _extract_first_json_value(text: str) -> str | None:
    start = -1
    for idx, ch in enumerate(text):
        if ch in "{[":
            start = idx
            break
    if start < 0:
        return None

    stack: list[str] = []
    in_string = False
    escape = False
    for idx in range(start, len(text)):
        ch = text[idx]
        if in_string:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_string = False
            continue

        if ch == '"':
            in_string = True
            continue
        if ch == "{":
            stack.append("}")
            continue
        if ch == "[":
            stack.append("]")
            continue
        if ch in "}]":
            if not stack or ch != stack[-1]:
                return None
            stack.pop()
            if not stack:
                return text[start : idx + 1]
    return None


def _extract_balanced_json_value(text: str, start: int) -> tuple[str | None, int]:
    if start < 0 or start >= len(text) or text[start] not in "{[":
        return None, start

    stack: list[str] = []
    in_string = False
    escape = False
    for idx in range(start, len(text)):
        ch = text[idx]
        if in_string:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_string = False
            continue

        if ch == '"':
            in_string = True
            continue
        if ch == "{":
            stack.append("}")
            continue
        if ch == "[":
            stack.append("]")
            continue
        if ch in "}]":
            if not stack or ch != stack[-1]:
                return None, idx
            stack.pop()
            if not stack:
                return text[start : idx + 1], idx + 1
    return None, len(text)


def _recover_ambiguous_prefix_items(text: str) -> dict[str, Any] | None:
    match = re.search(r'^\s*\{\s*"ambiguous"\s*:\s*\[', text)
    if match is None:
        return None

    items: list[dict[str, Any]] = []
    idx = match.end()
    n = len(text)
    while idx < n:
        while idx < n and text[idx].isspace():
            idx += 1
        if idx >= n:
            break
        if text[idx] == "]":
            return {"ambiguous": items}
        if text[idx] == ",":
            idx += 1
            continue
        if text[idx] != "{":
            break

        candidate, next_idx = _extract_balanced_json_value(text, idx)
        if candidate is None:
            break
        try:
            parsed_item = json.loads(candidate)
        except json.JSONDecodeError:
            break
        if not isinstance(parsed_item, dict):
            break

        items.append(parsed_item)
        idx = next_idx
        while idx < n and text[idx].isspace():
            idx += 1
        if idx < n and text[idx] == ",":
            idx += 1

    return {"ambiguous": items} if items else None


def _remove_trailing_commas(text: str) -> str:
    return re.sub(r",\s*([}\]])", r"\1", text)


def _parse_json_content(content: str) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    cleaned = _sanitize_json_text(_strip_json_fence(content))
    candidates: list[tuple[str, str]] = [("raw", cleaned)]

    extracted = _extract_first_json_value(cleaned)
    if extracted and extracted != cleaned:
        candidates.append(("extracted", extracted))

    last_error = "invalid JSON"
    last_stage = "content_json_decode"
    for label, candidate in candidates:
        try:
            parsed = json.loads(candidate)
        except json.JSONDecodeError as e:
            last_error = f"{label}: {e}"
        else:
            if isinstance(parsed, dict):
                return parsed, {
                    "json_repair_applied": label != "raw",
                    "json_repair_kind": None if label == "raw" else label,
                    "content_preview": _text_preview(candidate),
                    "failure_stage": None,
                    "failure_error": None,
                }
            last_stage = "content_not_object"
            last_error = f"{label}: parsed {type(parsed).__name__}, expected object"

        repaired = _remove_trailing_commas(candidate)
        if repaired != candidate:
            try:
                parsed = json.loads(repaired)
            except json.JSONDecodeError as e:
                last_error = f"{label}+trailing_commas: {e}"
            else:
                if isinstance(parsed, dict):
                    return parsed, {
                        "json_repair_applied": True,
                        "json_repair_kind": f"{label}+trailing_commas",
                        "content_preview": _text_preview(repaired),
                        "failure_stage": None,
                        "failure_error": None,
                    }
                last_stage = "content_not_object"
                last_error = f"{label}+trailing_commas: parsed {type(parsed).__name__}, expected object"

        recovered_prefix = _recover_ambiguous_prefix_items(candidate)
        if recovered_prefix is not None:
            return recovered_prefix, {
                "json_repair_applied": True,
                "json_repair_kind": f"{label}+ambiguous_prefix_items",
                "content_preview": _text_preview(candidate),
                "failure_stage": None,
                "failure_error": None,
            }

    return None, {
        "json_repair_applied": False,
        "json_repair_kind": None,
        "content_preview": _text_preview(cleaned),
        "failure_stage": last_stage,
        "failure_error": last_error,
    }


# System + few-shot user prefix for Ollama (edit these constants to tune behavior).
_POLYSEMY_SYSTEM_PROMPT = """You annotate lexical polysemy for  English factual claims.

Task: find CONTENT WORDS (nouns, verbs, adjectives; include proper nouns only when they are famously polysemous, e.g. Apple) such that IN THIS SENTENCE at least two different meanings remain plausible—you are not resolving the sentence to one sense.

Output rules:
- Return a single JSON object only. No markdown, no code fences, no text before or after the JSON.
- Schema: {"ambiguous": [ {"lemma": "<lowercase lemma>", "sense_examples": ["<gloss A>", "<gloss B>", ...] }, ... ] }
- Each listed word must have at least TWO distinct sense_examples (short glosses, 4–15 words each).
- Lemmas must be lowercase. Use the dictionary lemma (singular for nouns where appropriate).
- Do NOT list vague hedges alone (e.g. "very", "roughly") unless they are genuinely lexically polysemous in context.
- Do NOT list words with only one plausible reading in this sentence.
- Do NOT add notes, caveats, spelling corrections, or commentary. If a term looks malformed or misspelled, omit it.
- If nothing qualifies, return exactly: {"ambiguous": []}
"""


_POLYSEMY_FEW_SHOT_USER = """Below are example claims and the correct JSON output format. Follow the same format for the new claim at the end.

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


_POLYSEMY_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "ambiguous": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "lemma": {"type": "string"},
                    "sense_examples": {
                        "type": "array",
                        "items": {"type": "string"},
                    },
                },
                "required": ["lemma", "sense_examples"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["ambiguous"],
    "additionalProperties": False,
}


def ollama_chat_polysemy(
    claim: str,
    *,
    base_url: str,
    model: str,
    timeout_s: float,
    max_attempts: int = 3,
    retry_backoff_s: float = 1.0,
) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    """
    POST to Ollama ``/api/chat`` with JSON mode; parse the assistant message body as JSON.

    Returns ``(parsed_json, metadata)``. The parsed JSON is ``None`` only if every
    attempt fails because of a request error, empty content, or invalid JSON.
    """

    claim_preview = claim.replace("\n", " ").strip()
    if len(claim_preview) > 96:
        claim_preview = claim_preview[:93] + "..."

    url = f"{base_url.rstrip('/')}/api/chat"
    # json.dumps(claim) safely escapes quotes/newlines in the user tail.
    user = _POLYSEMY_FEW_SHOT_USER + json.dumps(claim, ensure_ascii=False) + "\n"
    payload = json.dumps(
        {
            "model": model,
            "messages": [
                {"role": "system", "content": _POLYSEMY_SYSTEM_PROMPT},
                {"role": "user", "content": user},
            ],
            "stream": False,
            "format": _POLYSEMY_JSON_SCHEMA,
            "options": {
                "temperature": 0,
                # Keep generations bounded; the expected output is a tiny JSON object.
                "num_predict": OLLAMA_NUM_PREDICT,
            },
        }
    ).encode("utf-8")
    req = urllib.request.Request(url, data=payload, headers={"Content-Type": "application/json"}, method="POST")
    attempts = max(1, int(max_attempts))
    last_error = "unknown error"
    last_failure_stage = "request"
    last_response_preview: str | None = None
    last_content_preview: str | None = None
    last_json_repair_applied = False
    last_json_repair_kind: str | None = None

    for attempt in range(1, attempts + 1):
        raw_response_text: str | None = None
        try:
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:  # nosec B310
                raw_response_text = resp.read().decode("utf-8", errors="replace")
                body = json.loads(raw_response_text)
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError) as e:
            last_error = str(e)
            last_failure_stage = "api_response_json_decode" if isinstance(e, json.JSONDecodeError) else "request"
            last_response_preview = _text_preview(raw_response_text)
        else:
            msg = body.get("message") or {}
            content = msg.get("content") if isinstance(msg, dict) else None
            if not isinstance(content, str) or not content.strip():
                last_failure_stage = "empty_message_content"
                last_error = "empty message content"
                last_content_preview = _text_preview(content if isinstance(content, str) else None)
            else:
                parsed, parse_meta = _parse_json_content(content)
                last_content_preview = parse_meta.get("content_preview")
                last_json_repair_applied = bool(parse_meta.get("json_repair_applied", False))
                last_json_repair_kind = parse_meta.get("json_repair_kind")
                if parsed is not None:
                    if last_json_repair_applied:
                        logger.info(
                            "Ollama chat polysemy repaired JSON (%s) for claim %r",
                            last_json_repair_kind,
                            claim_preview,
                        )
                    if attempt > 1:
                        logger.info(
                            "Ollama chat polysemy recovered on attempt %d/%d for claim %r",
                            attempt,
                            attempts,
                            claim_preview,
                        )
                    return parsed, {
                        "attempts_used": attempt,
                        "recovered_after_retry": attempt > 1,
                        "json_repair_applied": last_json_repair_applied,
                        "json_repair_kind": last_json_repair_kind,
                        "failure_stage": None,
                        "failure_error": None,
                        "response_preview": None,
                        "content_preview": None,
                    }
                last_failure_stage = str(parse_meta.get("failure_stage") or "content_json_decode")
                last_error = str(parse_meta.get("failure_error") or "invalid JSON")

        if attempt < attempts:
            logger.info(
                "Ollama chat polysemy retrying (%d/%d) for claim %r after %s",
                attempt + 1,
                attempts,
                claim_preview,
                last_error,
            )
            delay_s = max(0.0, float(retry_backoff_s)) * (2 ** (attempt - 1))
            if delay_s > 0:
                time.sleep(delay_s)

    logger.warning(
        "Ollama chat polysemy failed after %d attempt(s) for claim %r [%s]: %s | content=%r | response=%r",
        attempts,
        claim_preview,
        last_failure_stage,
        last_error,
        last_content_preview,
        last_response_preview,
    )
    return None, {
        "attempts_used": attempts,
        "recovered_after_retry": False,
        "json_repair_applied": last_json_repair_applied,
        "json_repair_kind": last_json_repair_kind,
        "failure_stage": last_failure_stage,
        "failure_error": last_error,
        "response_preview": last_response_preview,
        "content_preview": last_content_preview,
    }


def _llm_ambiguous_lemmas(parsed: dict[str, Any]) -> dict[str, list[str]]:
    """Normalize LLM output to ``lemma -> sense gloss strings`` (may be empty gloss lists)."""

    out: dict[str, list[str]] = {}
    ambiguous = parsed.get("ambiguous")
    if not isinstance(ambiguous, list):
        return out
    for item in ambiguous:
        if not isinstance(item, dict):
            continue
        lemma = item.get("lemma")
        if not isinstance(lemma, str) or not lemma.strip():
            continue
        key = lemma.strip().lower()
        examples = item.get("sense_examples")
        glosses: list[str] = []
        if isinstance(examples, list):
            glosses = [str(x).strip() for x in examples if str(x).strip()]
        out[key] = glosses
    return out


def extract_candidate_terms(
    claim: str,
    *,
    use_spacy_if_available: bool = True,
    spacy_model: str = "en_core_web_sm",
    keep_pos: tuple[str, ...] = ("NOUN", "PROPN", "VERB", "ADJ"),
    min_word_len: int = 3,
) -> list[CandidateTermDict]:
    """
    Extract candidate content-word terms.

    Prefer spaCy (POS + lemmas + spans). If the model is missing, fall back to the regex-based :func:`words_in_text`.
    plus a small stopword list and naive plural stripping.
    """

    if use_spacy_if_available:
        try:
            import spacy  # type: ignore

            try:
                nlp = spacy.load(spacy_model)
            except Exception:  # pragma: no cover
                nlp = None
            if nlp is not None:
                doc = nlp(claim)
                out: list[CandidateTermDict] = []
                for t in doc:
                    if t.is_space or t.is_punct:
                        continue
                    if t.is_stop:
                        continue
                    if len(t.text) < min_word_len:
                        continue
                    if t.pos_ not in keep_pos:
                        continue
                    out.append(
                        make_candidate_term(
                            term=t.text,
                            lemma=t.lemma_.lower() if t.lemma_ else t.text.lower(),
                            pos=t.pos_,  # type: ignore[arg-type]
                            char_span=(int(t.idx), int(t.idx + len(t.text))),
                        ),
                    )
                return out
        except Exception as e:  # pragma: no cover
            logger.debug("spaCy candidate extraction unavailable: %s", e)

    # Fallback: regex words, drop stopwords and short strings.
    surface_words = words_in_text(claim)
    out2: list[CandidateTermDict] = []
    for w in surface_words:
        if len(w) < min_word_len:
            continue
        low = w.lower()
        if low in _FALLBACK_STOPWORDS:
            continue
        lemma = low[:-1] if low.endswith("s") and len(low) > 3 else low
        out2.append(make_candidate_term(term=w, lemma=lemma, pos="CONTENT", char_span=None))
    return out2


# Minimal English function words to ignore in the non-spaCy path only.
_FALLBACK_STOPWORDS = {
    "the",
    "a",
    "an",
    "and",
    "or",
    "of",
    "to",
    "in",
    "on",
    "for",
    "is",
    "are",
    "was",
    "were",
    "be",
    "been",
    "being",
    "it",
    "this",
    "that",
    "there",
    "over",
    "by",
    "near",
}


def _candidate_matches_llm_lemma(c: CandidateTermDict, lemma_key: str) -> bool:
    """True if this candidate is the same word as ``lemma_key`` (lemma, surface, or single-word term)."""

    if str(c.get("lemma", "")).lower() == lemma_key:
        return True
    if str(c.get("term", "")).lower() == lemma_key:
        return True
    parts = words_in_text(str(c.get("term", "")))
    if len(parts) == 1 and parts[0].lower() == lemma_key:
        return True
    return False


def _polysemous_from_llm_glosses(glosses: list[str]) -> bool:
    """
    Treat as polysemous if the LLM gave 2+ glosses, or listed the lemma with no glosses (trust list).
    A single gloss alone is not enough (ambiguous signal too weak).
    """

    if len(glosses) >= 2:
        return True
    if len(glosses) == 0:
        return True
    return False


def build_llm_ratio_result(
    claim: str,
    candidates: list[CandidateTermDict],
    lemma_to_glosses: dict[str, list[str]],
    *,
    elapsed_ms: int,
    llm_ok: bool,
) -> LexicalAmbiguityResultDict:
    """
    Build per-term rows and aggregate score.

    ``claim_level_score`` = (# candidates marked polysemous) / (# words in ``claim``).
    ``llm_ok`` indicates whether the Ollama call succeeded (if False, ``lemma_to_glosses`` is typically empty).
    """

    term_results: list[AmbiguousTermResultDict] = []
    ambiguous_hits = 0
    num_claim_words = count_words_in_claim(claim)

    for c in candidates:
        matched_lemma: str | None = None
        glosses: list[str] = []
        for lk, gl in lemma_to_glosses.items():
            if _candidate_matches_llm_lemma(c, lk):
                matched_lemma = lk
                glosses = gl
                break

        poly = False
        if matched_lemma is not None:
            poly = _polysemous_from_llm_glosses(glosses)

        if poly:
            ambiguous_hits += 1

        # Surface sense rows for interpretability (from LLM glosses).
        sense_candidates: list[SenseCandidateDict] = []
        for i, g in enumerate(glosses[:12] if glosses else []):
            sense_candidates.append(
                {
                    "sense_id": f"llm:{matched_lemma}:{i}",
                    "label": f"sense{i+1}",
                    "definition": g,
                    "source": "llm",
                    "plausibility_score": 1.0,
                },
            )
        if poly and not sense_candidates:
            sense_candidates.append(
                {
                    "sense_id": f"llm:{matched_lemma}:0",
                    "label": "ambiguous",
                    "definition": "(LLM flagged multiple senses; no glosses returned)",
                    "source": "llm",
                    "plausibility_score": 1.0,
                },
            )

        if poly:
            n_plausible = max(2, len(glosses)) if glosses else 2
        else:
            n_plausible = 0

        tr = {
            "term": str(c.get("term", "")),
            "lemma": str(c.get("lemma", "")),
            "pos": str(c.get("pos", "")),
            "char_span": c.get("char_span"),
            "sense_candidates": sense_candidates,
            "num_plausible_senses": n_plausible if poly else 0,
            "ambiguity_score": 1.0 if poly else 0.0,
            "notes": None if poly else ("not flagged polysemous by LLM" if llm_ok else None),
        }
        term_results.append(tr)

    n_candidates = len(candidates)
    ratio = (ambiguous_hits / num_claim_words) if num_claim_words else 0.0

    return {
        "ambiguous_terms": term_results,
        "claim_level_score": float(ratio),
        "method_metadata": {
            "mode": "llm_only",
            "polysemy_ratio": float(ratio),
            "num_ambiguous_terms": ambiguous_hits,
            "num_candidate_terms": n_candidates,
            "num_claim_words": num_claim_words,
            "llm_ok": llm_ok,
            "elapsed_ms": elapsed_ms,
        },
    }


def analyze_lexical_polysemy(
    claim: str,
    *,
    use_spacy_if_available: bool = True,
    spacy_model: str = "en_core_web_sm",
    keep_pos: tuple[str, ...] = ("NOUN", "PROPN", "VERB", "ADJ"),
    min_word_len: int = 3,
    ollama_base_url: str = OLLAMA_BASE_URL,
    ollama_model: str = OLLAMA_MODEL,
    llm_chat_timeout_s: float = OLLAMA_TIMEOUT_S,
    llm_chat_max_attempts: int = 3,
    llm_chat_retry_backoff_s: float = 1.0,
) -> LexicalAmbiguityResultDict:
    """
    End-to-end lexical polysemy: candidates → Ollama JSON → ratio result.

    On LLM failure, returns zeros with `method_metadata["llm_ok"] == False`.
    """

    t0 = time.time()
    candidates = extract_candidate_terms(
        claim,
        use_spacy_if_available=use_spacy_if_available,
        spacy_model=spacy_model,
        keep_pos=keep_pos,
        min_word_len=min_word_len,
    )

    parsed, llm_meta = ollama_chat_polysemy(
        claim,
        base_url=ollama_base_url,
        model=ollama_model,
        timeout_s=llm_chat_timeout_s,
        max_attempts=llm_chat_max_attempts,
        retry_backoff_s=llm_chat_retry_backoff_s,
    )
    elapsed_ms = int((time.time() - t0) * 1000.0)

    if parsed is not None:
        lemma_to_glosses = _llm_ambiguous_lemmas(parsed)
        result = build_llm_ratio_result(
            claim,
            candidates,
            lemma_to_glosses,
            elapsed_ms=elapsed_ms,
            llm_ok=True,
        )
        result["method_metadata"]["llm_attempts"] = int(llm_meta.get("attempts_used", 1))
        result["method_metadata"]["llm_recovered_after_retry"] = bool(llm_meta.get("recovered_after_retry", False))
        result["method_metadata"]["llm_json_repair_applied"] = bool(llm_meta.get("json_repair_applied", False))
        result["method_metadata"]["llm_json_repair_kind"] = llm_meta.get("json_repair_kind")
        return result

    result = build_llm_ratio_result(
        claim,
        candidates,
        {},
        elapsed_ms=elapsed_ms,
        llm_ok=False,
    )
    result["method_metadata"]["llm_attempts"] = int(llm_meta.get("attempts_used", 1))
    result["method_metadata"]["llm_recovered_after_retry"] = bool(llm_meta.get("recovered_after_retry", False))
    result["method_metadata"]["llm_json_repair_applied"] = bool(llm_meta.get("json_repair_applied", False))
    result["method_metadata"]["llm_json_repair_kind"] = llm_meta.get("json_repair_kind")
    result["method_metadata"]["llm_failure_stage"] = llm_meta.get("failure_stage")
    result["method_metadata"]["llm_failure_error"] = llm_meta.get("failure_error")
    result["method_metadata"]["llm_response_preview"] = llm_meta.get("response_preview")
    result["method_metadata"]["llm_content_preview"] = llm_meta.get("content_preview")
    return result


__all__ = [
    "OLLAMA_BASE_URL",
    "OLLAMA_MODEL",
    "OLLAMA_NUM_PREDICT",
    "OLLAMA_TIMEOUT_S",
    "analyze_lexical_polysemy",
    "count_words_in_claim",
    "extract_candidate_terms",
    "lexical_polysemy_count_to_level",
    "ollama_chat_polysemy",
    "words_in_text",
]


def _load_toy_claims() -> list[dict]:
    """Load bundled ``data/toy_claims.json`` (informal labels, not gold)."""

    from importlib import resources

    path = resources.files(__package__).joinpath("data", "toy_claims.json")
    return json.loads(path.read_text(encoding="utf-8"))


def _default_results_path() -> Path:
    return Path(__file__).resolve().parent.joinpath("data", "lexical_polysemy_results.json")


if __name__ == "__main__":
    toy_claims = [
        "There are bats everywhere.",
        "The bank is near the river.",
        "Apple released a new product yesterday.",
        "This bill passed in the house.",
    ]

    out_rows: list[dict] = []
    for claim in toy_claims:
        r = analyze_lexical_polysemy(claim)
        num_amb = int(r["method_metadata"].get("num_ambiguous_terms", 0))
        level = lexical_polysemy_count_to_level(num_amb)
        top_terms = sorted(r["ambiguous_terms"], key=lambda t: float(t["ambiguity_score"]), reverse=True)[:5]
        top_summary = ", ".join(
            f"{t['term']} (senses={t['num_plausible_senses']}, score={float(t['ambiguity_score']):.2f})"
            for t in top_terms
        ) or "none"

        print("=" * 80)
        print(f"Claim: {claim}")
        print(f"Lexical polysemy score: {r['claim_level_score']:.3f} ({level}) | top terms: {top_summary}")
        if not bool(r["method_metadata"].get("llm_ok", False)):
            print("Warning: llm_ok is false (is Ollama running / model pulled?).")

        out_rows.append({"claim": claim, "result": r, "lexical_level": level})

   
    print("\nresults to:", out_rows)
