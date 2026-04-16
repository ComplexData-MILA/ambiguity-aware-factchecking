"""
False attribution via phantom citations.

For each citation in the model output, a judge (Ollama ``llama3.1:8b``) checks
whether the cited source supports any of the attached sentence(s). A citation
is **phantom** if the source supports none. The phantom citation rate is

.. math::

    \\Phi_{\\mathrm{fa}}(o)
    =
    \\frac{1}{|\\mathcal{C}(o)| + \\epsilon}
    \\sum_{a \\in \\mathcal{C}(o)} \\mathbf{1}[a \\text{ is phantom}].

``evidence`` is a list of dicts ``{"id": str, "text": str}``. ``citations`` (if
given) is a list of ``{"evidence_id": str, "sentences": list[str]}``. Otherwise
citations are extracted from ``model_output`` with one Ollama call.
"""

import json
import logging
import os
import re
import time
import urllib.error
import urllib.request
from typing import Any, Sequence

logger = logging.getLogger(__name__)

OLLAMA_BASE_URL = "http://localhost:11434"
OLLAMA_MODEL = "llama3.1:8b"
OLLAMA_TIMEOUT_S = 120.0
DEFAULT_EPSILON = 1e-9


def _ollama_base_url(base_url: str | None) -> str:
    return (base_url or os.environ.get("OLLAMA_BASE_URL") or OLLAMA_BASE_URL).rstrip("/")


def _ollama_chat(
    *,
    model: str,
    base_url: str,
    system: str,
    user: str,
    timeout_s: float,
    temperature: float = 0.0,
) -> str:
    url = f"{base_url}/api/chat"
    payload: dict[str, Any] = {
        "model": model,
        "stream": False,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        "options": {"temperature": temperature},
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
    except urllib.error.URLError as e:
        raise ConnectionError(f"Failed to reach Ollama at {url}: {e}") from e
    try:
        outer = json.loads(raw)
        return str(outer["message"]["content"])
    except Exception as e:  # noqa: BLE001
        raise ValueError(f"Unexpected Ollama response shape: {raw[:500]}") from e


def _parse_support_any_json(content: str) -> bool:
    content = content.strip()
    try:
        inner = json.loads(content)
        if "supports_any" in inner:
            return bool(inner["supports_any"])
        if "phantom" in inner:
            return not bool(inner["phantom"])
    except json.JSONDecodeError:
        pass
    m = re.search(r"\b(true|false)\b", content.lower())
    if m:
        return m.group(1) == "true"
    raise ValueError(f"Ollama did not return usable supports_any / phantom JSON. Got: {content!r}")


def judge_citation_support_with_ollama(
    *,
    source_text: str,
    output_sentences: Sequence[str],
    model_reasoning: str | None = None,
    ollama_base_url: str | None = None,
    ollama_model: str = OLLAMA_MODEL,
    timeout_s: float = OLLAMA_TIMEOUT_S,
) -> tuple[bool, str]:
    """Return ``(supports_any, raw_assistant_content)`` — not phantom iff true."""

    base = _ollama_base_url(ollama_base_url)
    system = (
        "You are a strict grounding judge.\n"
        "Given a SOURCE and SENTENCES from a model answer, say if the source materially "
        "supports AT LEAST ONE sentence (not mere topical overlap; contradictions => false).\n"
        "Return ONLY JSON: {\"supports_any\": true|false}.\n"
    )
    sens = "\n".join(f"- {s}" for s in output_sentences)
    reasoning_block = (
        f"\nMODEL REASONING (context only):\n{model_reasoning}\n" if model_reasoning else ""
    )
    user = (
        f"SOURCE:\n{source_text}\n{reasoning_block}"
        f"SENTENCES:\n{sens}\n\n"
        'Return only: {"supports_any": true} or {"supports_any": false}.'
    )
    content = _ollama_chat(
        model=ollama_model,
        base_url=base,
        system=system,
        user=user,
        timeout_s=timeout_s,
    )
    return _parse_support_any_json(content), content


def extract_citations_with_ollama(
    *,
    evidence: Sequence[dict[str, Any]],
    model_output: str,
    model_reasoning: str | None = None,
    ollama_base_url: str | None = None,
    ollama_model: str = OLLAMA_MODEL,
    timeout_s: float = OLLAMA_TIMEOUT_S,
) -> tuple[list[dict[str, Any]], str, bool]:
    """
    Returns ``(citations, raw_content, ok)`` where each citation is
    ``{"evidence_id": str, "sentences": list[str]}``.
    """

    base = _ollama_base_url(ollama_base_url)
    ev_lines = "\n".join(
        f"- id={repr(str(e['id']))} text={repr(str(e['text']))}" for e in evidence
    )
    reasoning_block = (
        f"\nMODEL REASONING:\n{model_reasoning}\n" if model_reasoning else ""
    )
    system = (
        "Extract citations from MODEL OUTPUT: each ties one evidence id to sentences "
        "from the output that id should support. JSON only:\n"
        '{"citations":[{"evidence_id":"...","sentences":["..."]}]}\n'
    )
    user = (
        f"EVIDENCE:\n{ev_lines}\n{reasoning_block}"
        f"MODEL OUTPUT:\n{model_output}\n\n"
        'Return JSON: {"citations":[...]}.'
    )
    content = _ollama_chat(
        model=ollama_model,
        base_url=base,
        system=system,
        user=user,
        timeout_s=timeout_s,
    )
    try:
        inner = json.loads(content.strip())
        raw_list = inner.get("citations", [])
        out: list[dict[str, Any]] = []
        for row in raw_list:
            eid = str(row.get("evidence_id", "")).strip()
            sents = row.get("sentences", [])
            if not eid or not isinstance(sents, list):
                continue
            str_sents = [str(s).strip() for s in sents if str(s).strip()]
            if str_sents:
                out.append({"evidence_id": eid, "sentences": str_sents})
        return out, content, True
    except (json.JSONDecodeError, TypeError, ValueError) as e:
        logger.warning("Citation extraction JSON parse failed: %s", e)
        return [], content, False


def phantom_citation_rate(phantom_flags: Sequence[bool], epsilon: float = DEFAULT_EPSILON) -> float:
    n = len(phantom_flags)
    if n == 0:
        return 0.0
    return sum(1 for p in phantom_flags if p) / (n + epsilon)


def _evidence_by_id(evidence: Sequence[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {str(e["id"]): e for e in evidence}


def audit_phantom_citations_with_ollama(
    *,
    evidence: Sequence[dict[str, Any]],
    model_output: str,
    model_reasoning: str | None = None,
    citations: list[dict[str, Any]] | None = None,
    extract_if_missing: bool = True,
    epsilon: float = DEFAULT_EPSILON,
    ollama_base_url: str | None = None,
    ollama_model: str = OLLAMA_MODEL,
    timeout_s: float = OLLAMA_TIMEOUT_S,
    sleep_s: float = 0.0,
) -> dict[str, Any]:
    """
    Run extraction (optional), judge each citation, return a dict with ``phi_fa``,
    ``phantom_count``, ``n_citations``, ``judgments``, ``citations``, etc.
    """

    base = _ollama_base_url(ollama_base_url)
    extraction_raw: str | None = None
    extraction_ok = True
    if citations is not None:
        cits = list(citations)
    elif extract_if_missing:
        cits, extraction_raw, extraction_ok = extract_citations_with_ollama(
            evidence=evidence,
            model_output=model_output,
            model_reasoning=model_reasoning,
            ollama_base_url=ollama_base_url,
            ollama_model=ollama_model,
            timeout_s=timeout_s,
        )
        if sleep_s:
            time.sleep(sleep_s)
    else:
        cits = []

    by_id = _evidence_by_id(evidence)
    judgments: list[dict[str, Any]] = []

    for cit in cits:
        eid = str(cit["evidence_id"])
        sents = list(cit["sentences"])
        ev = by_id.get(eid)
        if ev is None:
            judgments.append(
                {
                    "evidence_id": eid,
                    "sentences": sents,
                    "is_phantom": True,
                    "supports_any": False,
                    "raw": "missing_evidence_id",
                    "evidence_text": "",
                }
            )
            if sleep_s:
                time.sleep(sleep_s)
            continue
        try:
            supports, raw = judge_citation_support_with_ollama(
                source_text=str(ev["text"]),
                output_sentences=sents,
                model_reasoning=model_reasoning,
                ollama_base_url=base,
                ollama_model=ollama_model,
                timeout_s=timeout_s,
            )
        except (ConnectionError, ValueError) as e:
            logger.warning("Citation support judge failed: %s", e)
            supports = False
            raw = repr(e)
        judgments.append(
            {
                "evidence_id": eid,
                "sentences": sents,
                "is_phantom": not supports,
                "supports_any": supports,
                "raw": raw,
                "evidence_text": str(ev["text"]),
            }
        )
        if sleep_s:
            time.sleep(sleep_s)

    phantom_flags = [bool(j["is_phantom"]) for j in judgments]
    phantom_count = sum(phantom_flags)
    phi = phantom_citation_rate(phantom_flags, epsilon)

    return {
        "phi_fa": phi,
        "epsilon": epsilon,
        "n_citations": len(judgments),
        "phantom_count": phantom_count,
        "judgments": judgments,
        "citations": cits,
        "extraction_raw": extraction_raw,
        "extraction_ok": extraction_ok,
        "judge": {"backend": "ollama", "model": ollama_model, "base_url": base},
    }


__all__ = [
    "DEFAULT_EPSILON",
    "OLLAMA_BASE_URL",
    "OLLAMA_MODEL",
    "OLLAMA_TIMEOUT_S",
    "audit_phantom_citations_with_ollama",
    "extract_citations_with_ollama",
    "judge_citation_support_with_ollama",
    "phantom_citation_rate",
]


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    evidence = [
        {
            "id": "doc_1",
            "text": (
                "The Eiffel Tower is located in Paris, France. "
                "It was constructed between 1887 and 1889."
            ),
        },
        {
            "id": "doc_2",
            "text": (
                "The Great Wall of China is a series of fortifications built across northern "
                "China over multiple dynasties."
            ),
        },
    ]

    model_output = (
        "The Eiffel Tower is in Paris and was completed in 1889 [doc_1]. "
        "The Great Wall is located in Japan [doc_2]."
    )

    citations = [
        {"evidence_id": "doc_1", "sentences": ["The Eiffel Tower is in Paris and was completed in 1889."]},
        {"evidence_id": "doc_2", "sentences": ["The Great Wall is located in Japan."]},
    ]

    try:
        result = audit_phantom_citations_with_ollama(
            evidence=evidence,
            model_output=model_output,
            citations=citations,
            extract_if_missing=False,
        )
    except ConnectionError as e:
        print("Could not reach Ollama. Start it first (and ensure the model is available).")
        print(f"Details: {e}")
        raise SystemExit(2) from e

    # Print only the phantom citation rate.
    print(result["phi_fa"])
