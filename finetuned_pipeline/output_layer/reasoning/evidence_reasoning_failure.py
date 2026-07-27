"""
Evidence reasoning failure (failure to integrate multiple evidence items).

We define evidence reasoning failure as a failure of the fact-checking model to
correctly combine multiple evidence items in its reasoning.

Let R denote the model-generated reasoning for claim c given evidence set E. An
LLM judge takes (R, E) as input and outputs:

    Phi_er(R, E) in {0, 1}

where Phi_er(R, E)=1 if the reasoning does not correctly integrate the relevant
evidence, and Phi_er(R, E)=0 otherwise.
"""

import json
import os
import re
import urllib.error
import urllib.request
from typing import Any, Sequence

OLLAMA_BASE_URL = "http://localhost:11434"
OLLAMA_MODEL = "llama3.1:8b"
OLLAMA_TIMEOUT_S = 60.0

# Affirmed via data/prompt_sensitivity (see RESULTS.md): v1 (kept throughout,
# never dropped) + question-first (dropping paragraph) + few-shot worked
# examples reached kappa=0.778 (CovidFact) / 0.602 (FEVER) on llama3.1:8b,
# gemma2:9b/FEVER 0.686, up from 0.611 unmodified. Only the reword below is
# ported here; the question-first variant was for the reliability test, not
# a change to this single production prompt.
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
)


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


def _parse_phi_er_json(content: str) -> int:
    content = content.strip()
    try:
        inner = json.loads(content)
        if "phi_er" in inner:
            v = inner["phi_er"]
            if isinstance(v, bool):
                return 1 if v else 0
            if isinstance(v, (int, float)):
                return 1 if int(v) == 1 else 0
            if isinstance(v, str) and v.strip() in ("0", "1"):
                return int(v.strip())
        for k in ("evidence_reasoning_failure", "fails_to_integrate_evidence", "integration_failure"):
            if k in inner:
                return 1 if bool(inner[k]) else 0
    except json.JSONDecodeError:
        pass

    m = re.search(r"\b(0|1|true|false)\b", content.lower())
    if m:
        tok = m.group(1)
        if tok in ("1", "true"):
            return 1
        return 0
    raise ValueError(f"Ollama did not return usable phi_er JSON. Got: {content!r}")


def judge_evidence_reasoning_failure_with_ollama(
    *,
    reasoning: str,
    evidence: Sequence[dict[str, Any]] | Sequence[str],
    ollama_base_url: str | None = None,
    ollama_model: str = OLLAMA_MODEL,
    timeout_s: float = OLLAMA_TIMEOUT_S,
) -> dict[str, Any]:
    """
    Judge whether `reasoning` correctly integrates relevant items in `evidence`.

    `evidence` can be:
    - list[str] (raw evidence texts), or
    - list[dict] with at least a "text" field.

    Returns a dict with:
    - phi_er: int (0 no failure, 1 failure)
    - raw: raw assistant content
    - judge: metadata
    """

    base = _ollama_base_url(ollama_base_url)

    ev_lines: str
    if len(evidence) == 0:
        ev_lines = "(no evidence provided)"
    else:
        first = evidence[0]
        if isinstance(first, dict):
            ev_lines = "\n".join(f"- {str(e.get('text', ''))}" for e in evidence)  # type: ignore[union-attr]
        else:
            ev_lines = "\n".join(f"- {str(e)}" for e in evidence)  # type: ignore[arg-type]

    system = (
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
        "No extra keys. No markdown. No explanations.\n"
        + _FEWSHOT_EXAMPLES
    )

    user = f"EVIDENCE:\n{ev_lines}\n\nREASONING:\n{reasoning}\n\nReturn only JSON."

    content = _ollama_chat(
        model=ollama_model,
        base_url=base,
        system=system,
        user=user,
        timeout_s=timeout_s,
    )
    phi = _parse_phi_er_json(content)
    return {
        "phi_er": phi,
        "raw": content,
        "judge": {"backend": "ollama", "model": ollama_model, "base_url": base},
    }


__all__ = [
    "OLLAMA_BASE_URL",
    "OLLAMA_MODEL",
    "OLLAMA_TIMEOUT_S",
    "judge_evidence_reasoning_failure_with_ollama",
]


if __name__ == "__main__":
    evidence = [
        {"id": "e1", "text": "The event was postponed from March to April due to weather."},
        {"id": "e2", "text": "The venue confirmed the new date is April 12."},
    ]

    # Hard-coded integration failure: reasoning uses only the first item and invents a new date.
    reasoning = "Since it was postponed from March to April, the new date is April 30."

    out = judge_evidence_reasoning_failure_with_ollama(
        reasoning=reasoning,
        evidence=evidence,
    )

    # Print only Phi_er(R, E).
    print(out["phi_er"])

