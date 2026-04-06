"""
Lexical / polysemy ambiguity (LLM-only).

Pipeline:
1. **Candidates**: content words via spaCy (preferred) or regex + stopword filter.
2. **LLM**: Ollama ``/api/chat`` returns JSON listing polysemous lemmas and sense glosses (few-shot prompt).
3. **Align**: match each LLM lemma to at most one candidate (lemma / surface form).
4. **Score**: ``claim_level_score = (# polysemous hits among candidates) / (# words in claim)``.

"""

from __future__ import annotations

import json
import logging
import re
import time
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

_WORD_RE = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?")

logger = logging.getLogger(__name__)

OLLAMA_BASE_URL = "http://localhost:11434"
OLLAMA_MODEL = "llama3.1:8b"
OLLAMA_TIMEOUT_S = 120.0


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


@dataclass(frozen=True)
class SenseCandidate:
    sense_id: str
    label: str
    definition: str
    source: str
    plausibility_score: float


@dataclass(frozen=True)
class AmbiguousTermResult:
    term: str
    lemma: str
    pos: str
    char_span: tuple[int, int] | None
    sense_candidates: list[SenseCandidate]
    num_plausible_senses: int
    ambiguity_score: float
    notes: str | None = None


@dataclass(frozen=True)
class LexicalAmbiguityResult:
    ambiguous_terms: list[AmbiguousTermResult]
    claim_level_score: float
    method_metadata: dict


@dataclass(frozen=True)
class LexicalPolysemyConfig:
    use_spacy_if_available: bool = True
    spacy_model: str = "en_core_web_sm"
    keep_pos: tuple[str, ...] = ("NOUN", "PROPN", "VERB", "ADJ")
    min_word_len: int = 3
    llm_chat_timeout_s: float = OLLAMA_TIMEOUT_S


@dataclass(frozen=True)
class OllamaConfig:
    ollama_model: str = OLLAMA_MODEL
    ollama_base_url: str = OLLAMA_BASE_URL


# ---------------------------------------------------------------------------
# Candidate extraction (aligned to LLM lemmas)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CandidateTerm:
    """
    One content-word slot extracted from the claim.

    ``term`` / ``lemma`` are used to match Ollama JSON ``lemma`` keys; ``pos`` and ``char_span``
    come from spaCy when available.
    """

    term: str
    lemma: str
    pos: str
    char_span: tuple[int, int] | None


def _strip_json_fence(text: str) -> str:
    """Remove optional ```json ... ``` wrappers some models emit despite instructions."""

    t = text.strip()
    if t.startswith("```"):
        t = re.sub(r"^```(?:json)?\s*", "", t, flags=re.IGNORECASE)
        t = re.sub(r"\s*```\s*$", "", t)
    return t.strip()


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


def ollama_chat_polysemy(
    claim: str,
    *,
    base_url: str,
    model: str,
    timeout_s: float,
) -> dict[str, Any] | None:
    """
    POST to Ollama ``/api/chat`` with JSON mode; parse the assistant message body as JSON.

    Returns ``None`` on network errors, empty content, or invalid JSON.
    """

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
            "format": "json",
        }
    ).encode("utf-8")
    req = urllib.request.Request(url, data=payload, headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:  # nosec B310
            body = json.loads(resp.read().decode("utf-8"))
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError) as e:
        logger.warning("Ollama chat polysemy failed: %s", e)
        return None

    msg = body.get("message") or {}
    content = msg.get("content") if isinstance(msg, dict) else None
    if not isinstance(content, str) or not content.strip():
        logger.warning("Ollama chat polysemy: empty message content")
        return None
    try:
        return json.loads(_strip_json_fence(content))
    except json.JSONDecodeError as e:
        logger.warning("Ollama chat polysemy: invalid JSON in content: %s", e)
        return None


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


def extract_candidate_terms(claim: str, cfg: LexicalPolysemyConfig) -> list[CandidateTerm]:
    """
    Extract candidate content-word terms.

    Prefer spaCy (POS + lemmas + spans). If the model is missing, fall back to the regex-based :func:`words_in_text`.
    plus a small stopword list and naive plural stripping.
    """

    if cfg.use_spacy_if_available:
        try:
            import spacy  # type: ignore

            try:
                nlp = spacy.load(cfg.spacy_model)
            except Exception:  # pragma: no cover
                nlp = None
            if nlp is not None:
                doc = nlp(claim)
                out: list[CandidateTerm] = []
                for t in doc:
                    if t.is_space or t.is_punct:
                        continue
                    if t.is_stop:
                        continue
                    if len(t.text) < cfg.min_word_len:
                        continue
                    if t.pos_ not in cfg.keep_pos:
                        continue
                    out.append(
                        CandidateTerm(
                            term=t.text,
                            lemma=t.lemma_.lower() if t.lemma_ else t.text.lower(),
                            pos=t.pos_,
                            char_span=(int(t.idx), int(t.idx + len(t.text))),
                        )
                    )
                return out
        except Exception as e:  # pragma: no cover
            logger.debug("spaCy candidate extraction unavailable: %s", e)

    # Fallback: regex words, drop stopwords and short strings.
    surface_words = words_in_text(claim)
    out2: list[CandidateTerm] = []
    for w in surface_words:
        if len(w) < cfg.min_word_len:
            continue
        low = w.lower()
        if low in _FALLBACK_STOPWORDS:
            continue
        lemma = low[:-1] if low.endswith("s") and len(low) > 3 else low
        out2.append(CandidateTerm(term=w, lemma=lemma, pos="CONTENT", char_span=None))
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


def _candidate_matches_llm_lemma(c: CandidateTerm, lemma_key: str) -> bool:
    """True if this candidate is the same word as ``lemma_key`` (lemma, surface, or single-word term)."""

    if c.lemma.lower() == lemma_key:
        return True
    if c.term.lower() == lemma_key:
        return True
    parts = words_in_text(c.term)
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
    candidates: list[CandidateTerm],
    lemma_to_glosses: dict[str, list[str]],
    *,
    elapsed_ms: int,
    llm_ok: bool,
) -> LexicalAmbiguityResult:
    """
    Build per-term rows and aggregate score.

    ``claim_level_score`` = (# candidates marked polysemous) / (# words in ``claim``).
    ``llm_ok`` indicates whether the Ollama call succeeded (if False, ``lemma_to_glosses`` is typically empty).
    """

    term_results: list[AmbiguousTermResult] = []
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
        sense_candidates: list[SenseCandidate] = []
        for i, g in enumerate(glosses[:12] if glosses else []):
            sense_candidates.append(
                SenseCandidate(
                    sense_id=f"llm:{matched_lemma}:{i}",
                    label=f"sense{i+1}",
                    definition=g,
                    source="llm",
                    plausibility_score=1.0,
                )
            )
        if poly and not sense_candidates:
            sense_candidates.append(
                SenseCandidate(
                    sense_id=f"llm:{matched_lemma}:0",
                    label="ambiguous",
                    definition="(LLM flagged multiple senses; no glosses returned)",
                    source="llm",
                    plausibility_score=1.0,
                )
            )

        if poly:
            n_plausible = max(2, len(glosses)) if glosses else 2
        else:
            n_plausible = 0

        tr = AmbiguousTermResult(
            term=c.term,
            lemma=c.lemma,
            pos=c.pos,
            char_span=c.char_span,
            sense_candidates=sense_candidates,
            num_plausible_senses=n_plausible if poly else 0,
            ambiguity_score=1.0 if poly else 0.0,
            notes=None if poly else ("not flagged polysemous by LLM" if llm_ok else None),
        )
        term_results.append(tr)

    n_candidates = len(candidates)
    ratio = (ambiguous_hits / num_claim_words) if num_claim_words else 0.0

    return LexicalAmbiguityResult(
        ambiguous_terms=term_results,
        claim_level_score=float(ratio),
        method_metadata={
            "mode": "llm_only",
            "polysemy_ratio": float(ratio),
            "num_ambiguous_terms": ambiguous_hits,
            "num_candidate_terms": n_candidates,
            "num_claim_words": num_claim_words,
            "llm_ok": llm_ok,
            "elapsed_ms": elapsed_ms,
        },
    )


# ---------------------------------------------------------------------------
# Public scorer
# ---------------------------------------------------------------------------


class LexicalPolysemyScorer:
    """
    End-to-end lexical polysemy: candidates → Ollama JSON → ratio result.

    On LLM failure, returns zeros with ``method_metadata["llm_ok"] == False``.
    """

    def __init__(
        self,
        config: LexicalPolysemyConfig | None = None,
        ollama_config: OllamaConfig | None = None,
    ) -> None:
        self.config = config or LexicalPolysemyConfig()
        self.ollama_config = ollama_config or OllamaConfig()

    def analyze(self, claim: str) -> LexicalAmbiguityResult:
        """Run extraction + Ollama + alignment; see :func:`build_llm_ratio_result`."""

        t0 = time.time()
        candidates = extract_candidate_terms(claim, self.config)

        parsed = ollama_chat_polysemy(
            claim,
            base_url=self.ollama_config.ollama_base_url,
            model=self.ollama_config.ollama_model,
            timeout_s=self.config.llm_chat_timeout_s,
        )
        elapsed_ms = int((time.time() - t0) * 1000.0)

        if parsed is not None:
            lemma_to_glosses = _llm_ambiguous_lemmas(parsed)
            return build_llm_ratio_result(
                claim,
                candidates,
                lemma_to_glosses,
                elapsed_ms=elapsed_ms,
                llm_ok=True,
            )

        return build_llm_ratio_result(
            claim,
            candidates,
            {},
            elapsed_ms=elapsed_ms,
            llm_ok=False,
        )


def _load_toy_claims() -> list[dict]:
    """Load bundled ``data/toy_claims.json`` (informal labels, not gold)."""

    from importlib import resources

    path = resources.files(__package__).joinpath("data", "toy_claims.json")
    return json.loads(path.read_text(encoding="utf-8"))


def _default_results_path() -> Path:
    return Path(__file__).resolve().parent.joinpath("data", "lexical_polysemy_results.json")


if __name__ == "__main__":
    scorer = LexicalPolysemyScorer()

    # Hard-coded toy claims for quick manual testing (no CLI args).
    # Requires Ollama running; otherwise llm_ok will be false and score will be 0.
    toy_claims = [
        "There are bats everywhere.",
        "The bank is near the river.",
        "Apple released a new product yesterday.",
        "This bill passed in the house.",
    ]

    out_rows: list[dict] = []
    for claim in toy_claims:
        r = scorer.analyze(claim)
        num_amb = int(r.method_metadata.get("num_ambiguous_terms", 0))
        level = lexical_polysemy_count_to_level(num_amb)
        top_terms = sorted(r.ambiguous_terms, key=lambda t: t.ambiguity_score, reverse=True)[:5]
        top_summary = ", ".join(
            f"{t.term} (senses={t.num_plausible_senses}, score={t.ambiguity_score:.2f})" for t in top_terms
        ) or "none"

        print("=" * 80)
        print(f"Claim: {claim}")
        print(f"Lexical polysemy score: {r.claim_level_score:.3f} ({level}) | top terms: {top_summary}")
        if not bool(r.method_metadata.get("llm_ok", False)):
            print("Warning: llm_ok is false (is Ollama running / model pulled?).")

        out_rows.append({"claim": claim, "result": asdict(r), "lexical_level": level})

   
    print(f"\nresults to:",out_rows)
