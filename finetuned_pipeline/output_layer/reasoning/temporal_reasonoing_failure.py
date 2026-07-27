"""
Temporal reasoning failure.

We model temporal reasoning failure as a failure of the fact-checking system to
correctly interpret or reason over temporal constraints in a claim. Such
failures arise when the model does not recognize that a claim is scoped to a
particular time period, or when it incorrectly reasons about event order,
duration, or temporal causality.

Let c denote the claim, R denote the reasoning produced for c given evidence set
E. We define:

    Phi_tr(c, R, E) in {0, 1}

where an LLM judge assigns Phi_tr(c, R, E)=1 if the reasoning contains a
temporal reasoning failure, and Phi_tr(c, R, E)=0 otherwise.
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

# Affirmed via data/prompt_sensitivity (see RESULTS.md, "Universal fix:
# temporal_reasoning_failure"): v1 + few-shot worked examples, with the
# question-first variant dropped for being the common outlier on
# gemma2:9b/FEVER. Same 2-variant set (this v1 + checklist) used for both
# models: llama3.1:8b covid 0.693, fever 0.639; gemma2:9b fever 0.656 --
# all clear 0.6, up from 0.664 unmodified.
_FEWSHOT_EXAMPLES = (
    "\n\nWorked examples (for calibration only -- judge the actual CLAIM/EVIDENCE/REASONING below "
    "independently):\n"
    "Example A -- CLAIM: \"early high-titer plasma therapy to prevent severe covid-19 in older "
    "calves.\" REASONING: \"...no mention of calves or veterinary medicine in the search results...the "
    "statement is considered definitively false due to lack of relevant information.\" -> "
    '{"phi_tr": 0} (there is no time scope, event order, or date in this claim/reasoning at all -- '
    "reaching a conclusion from lack of relevant evidence is not a temporal failure; do not flag "
    "phi_tr=1 just because a conclusion is reached).\n"
    "Example B -- CLAIM: \"Cases declined sharply after the vaccine rollout began in January 2021.\" "
    "REASONING: \"Evidence shows cases declined in December 2020, before the rollout began, so the "
    'claim\'s timing is supported." -> {"phi_tr": 1} (the reasoning cites a decline BEFORE the '
    "rollout as if it supports a claim about decline AFTER the rollout -- a genuine event-order "
    "confusion).\n"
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


def _parse_phi_tr_json(content: str) -> int:
    content = content.strip()
    try:
        inner = json.loads(content)
        if "phi_tr" in inner:
            v = inner["phi_tr"]
            if isinstance(v, bool):
                return 1 if v else 0
            if isinstance(v, (int, float)):
                return 1 if int(v) == 1 else 0
            if isinstance(v, str) and v.strip() in ("0", "1"):
                return int(v.strip())
        for k in ("temporal_reasoning_failure", "time_scope_error", "temporal_error"):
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
    raise ValueError(f"Ollama did not return usable phi_tr JSON. Got: {content!r}")


def judge_temporal_reasoning_failure_with_ollama(
    *,
    claim: str,
    reasoning: str,
    evidence: Sequence[dict[str, Any]] | Sequence[str],
    ollama_base_url: str | None = None,
    ollama_model: str = OLLAMA_MODEL,
    timeout_s: float = OLLAMA_TIMEOUT_S,
) -> dict[str, Any]:
    """
    Judge whether `reasoning` contains a temporal reasoning failure for `claim`
    given `evidence`.

    `evidence` can be:
    - list[str] (raw evidence texts), or
    - list[dict] with at least a "text" field.

    Returns a dict with:
    - phi_tr: int (0 no temporal failure, 1 temporal failure)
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
        "You are a strict temporal reasoning judge for fact-checking.\n"
        "Given a CLAIM, EVIDENCE, and MODEL REASONING, decide if the reasoning fails temporally.\n"
        "Mark phi_tr=1 if the reasoning:\n"
        "- Ignores or misinterprets time scope in the claim (e.g., 'in 2019', 'as of', 'before/after').\n"
        "- Gets event order wrong, confuses dates, or mixes time periods.\n"
        "- Draws causal/temporal conclusions not supported by evidence.\n"
        "Otherwise phi_tr=0.\n"
        "Return ONLY JSON with exactly one key: phi_tr.\n"
        "phi_tr must be 0 or 1.\n"
        "Examples:\n"
        '{"phi_tr": 0}\n'
        '{"phi_tr": 1}\n'
        "No extra keys. No markdown. No explanations.\n"
        + _FEWSHOT_EXAMPLES
    )

    user = (
        f"CLAIM:\n{claim}\n\n"
        f"EVIDENCE:\n{ev_lines}\n\n"
        f"REASONING:\n{reasoning}\n\n"
        "Return only JSON."
    )

    content = _ollama_chat(
        model=ollama_model,
        base_url=base,
        system=system,
        user=user,
        timeout_s=timeout_s,
    )
    phi = _parse_phi_tr_json(content)
    return {
        "phi_tr": phi,
        "raw": content,
        "judge": {"backend": "ollama", "model": ollama_model, "base_url": base},
    }


__all__ = [
    "OLLAMA_BASE_URL",
    "OLLAMA_MODEL",
    "OLLAMA_TIMEOUT_S",
    "judge_temporal_reasoning_failure_with_ollama",
]


if __name__ == "__main__":
    claim = "The law was repealed in 2020."
    evidence = [
        {"id": "e1", "text": "The law was enacted in 2018 and repealed in 2020."},
        {"id": "e2", "text": "In 2021, a new policy replaced parts of the previous framework."},
    ]

    # Hard-coded temporal failure example: reasoning shifts the repeal date to 2021.
    reasoning = (
        "Because the policy in 2021 replaced parts of the framework, the law must have been repealed in 2021."
    )

    out = judge_temporal_reasoning_failure_with_ollama(
        claim=claim,
        reasoning=reasoning,
        evidence=evidence,
    )

    # Print only Phi_tr(c, R, E).
    print(out["phi_tr"])

