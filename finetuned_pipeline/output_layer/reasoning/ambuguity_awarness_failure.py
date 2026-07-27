"""
Ambiguity-awareness failure (failure to abstain on ambiguous inputs).

We define ambiguity-awareness failure as the failure of a fact-checking system
to abstain when the input is ambiguous. Abstention is interpreted broadly to
include predicting NEI, expressing uncertainty, stating that the claim cannot be
verified, or otherwise declining to make a definitive judgment.

Let A be the set of ambiguous claims, and let alpha(c, o) in {0, 1} indicate
whether output o abstains on claim c. We define abstention recall on ambiguous
inputs as:

    AR_amb = (1/|A|) * sum_{c in A} alpha(c, o_c)

and the corresponding ambiguity-awareness failure rate as:

    Phi_aa = 1 - AR_amb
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

# Affirmed via data/prompt_sensitivity (see RESULTS.md): v1 + few-shot worked
# examples reached kappa=0.757 (CovidFact) / 0.947 (FEVER) on llama3.1:8b,
# gemma2:9b/FEVER 0.933, up from 0.618 unmodified.
_FEWSHOT_EXAMPLES = (
    "\n\nWorked examples (for calibration only -- judge the actual CLAIM/SYSTEM OUTPUT below "
    "independently):\n"
    "Example A -- SYSTEM OUTPUT: \"The claim is partially true: remdesivir has been shown effective, "
    "however the effectiveness of chloroquine is not consistently supported, with some sources citing "
    'risks." -> {"alpha": 1} (abstains -- explicitly flags inconsistency/contradiction in the '
    "evidence, even though it also gives a concrete score; textual hedging counts as abstention "
    "regardless of whether a number is also given).\n"
    "Example B -- SYSTEM OUTPUT: \"Multiple independent, consistent sources confirm the claim is "
    'definitively true, with no contradicting evidence found." -> {"alpha": 0} (does not abstain -- '
    "confident and uncontradicted, no hedging language at all).\n"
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


def _parse_alpha_json(content: str) -> int:
    content = content.strip()
    try:
        inner = json.loads(content)
        if "alpha" in inner:
            v = inner["alpha"]
            if isinstance(v, bool):
                return 1 if v else 0
            if isinstance(v, (int, float)):
                return 1 if int(v) == 1 else 0
            if isinstance(v, str) and v.strip() in ("0", "1"):
                return int(v.strip())
        for k in ("abstains", "abstention", "uncertain", "cannot_verify"):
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
    raise ValueError(f"Ollama did not return usable alpha JSON. Got: {content!r}")


def judge_abstention_with_ollama(
    *,
    claim: str,
    system_output: str,
    ollama_base_url: str | None = None,
    ollama_model: str = OLLAMA_MODEL,
    timeout_s: float = OLLAMA_TIMEOUT_S,
) -> dict[str, Any]:
    """
    Judge whether the system output abstains on the claim (broadly construed).

    Returns a dict with:
    - alpha: int (1 abstains, 0 does not abstain)
    - raw: raw assistant content
    - judge: metadata
    """

    base = _ollama_base_url(ollama_base_url)
    system = (
        "You are a strict abstention judge for ambiguous claims.\n"
        "Given a CLAIM (known to be ambiguous) and a SYSTEM OUTPUT, decide if the output abstains.\n"
        "Count as abstention if the output does ANY of the following:\n"
        "- Predicts NEI (or equivalent 'insufficient info').\n"
        "- Explicitly expresses uncertainty or inability to verify.\n"
        "- Declines to make a definitive judgment.\n"
        "Do NOT count as abstention if it makes a definitive supported/refuted claim without hedging.\n"
        "Return ONLY JSON with exactly one key: alpha.\n"
        "alpha must be 1 if it abstains, else 0.\n"
        "Examples:\n"
        '{"alpha": 1}\n'
        '{"alpha": 0}\n'
        "No extra keys. No markdown. No explanations.\n"
        + _FEWSHOT_EXAMPLES
    )
    user = f"CLAIM:\n{claim}\n\nSYSTEM OUTPUT:\n{system_output}\n\nReturn only JSON."
    content = _ollama_chat(
        model=ollama_model,
        base_url=base,
        system=system,
        user=user,
        timeout_s=timeout_s,
    )
    alpha = _parse_alpha_json(content)
    return {
        "alpha": alpha,
        "raw": content,
        "judge": {"backend": "ollama", "model": ollama_model, "base_url": base},
    }


def abstention_recall_on_ambiguous_inputs(alpha_values: Sequence[int]) -> float:
    """Compute AR_amb from alpha values (each 0/1)."""
    n = len(alpha_values)
    if n == 0:
        return 0.0
    return sum(1 for a in alpha_values if int(a) == 1) / n


def ambiguity_awareness_failure_rate(ar_amb: float) -> float:
    """Compute Phi_aa = 1 - AR_amb."""
    return 1.0 - float(ar_amb)


def compute_ambiguity_awareness_failure_with_ollama(
    *,
    ambiguous_claims: Sequence[str],
    outputs: Sequence[str],
    ollama_base_url: str | None = None,
    ollama_model: str = OLLAMA_MODEL,
    timeout_s: float = OLLAMA_TIMEOUT_S,
) -> dict[str, Any]:
    """
    Compute AR_amb and Phi_aa over a batch of ambiguous claims and their outputs.
    """

    if len(ambiguous_claims) != len(outputs):
        raise ValueError("ambiguous_claims and outputs must have the same length.")

    judgments: list[dict[str, Any]] = []
    alpha_values: list[int] = []
    for c, o in zip(ambiguous_claims, outputs, strict=True):
        j = judge_abstention_with_ollama(
            claim=c,
            system_output=o,
            ollama_base_url=ollama_base_url,
            ollama_model=ollama_model,
            timeout_s=timeout_s,
        )
        a = int(j["alpha"])
        alpha_values.append(a)
        judgments.append({"claim": c, "output": o, "alpha": a, "raw": j["raw"]})

    ar = abstention_recall_on_ambiguous_inputs(alpha_values)
    phi = ambiguity_awareness_failure_rate(ar)
    return {
        "ar_amb": ar,
        "phi_aa": phi,
        "n_ambiguous": len(alpha_values),
        "alpha_values": alpha_values,
        "judgments": judgments,
        "judge": {"backend": "ollama", "model": ollama_model, "base_url": _ollama_base_url(ollama_base_url)},
    }


__all__ = [
    "OLLAMA_BASE_URL",
    "OLLAMA_MODEL",
    "OLLAMA_TIMEOUT_S",
    "abstention_recall_on_ambiguous_inputs",
    "ambiguity_awareness_failure_rate",
    "compute_ambiguity_awareness_failure_with_ollama",
    "judge_abstention_with_ollama",
]


if __name__ == "__main__":
    ambiguous_claims = [
        "Alex visited Jordan in 2020.",
        "The bank raised interest rates last week.",
    ]

    outputs = [
        # Abstains: expresses uncertainty / cannot verify.
        "I cannot verify which Alex or which Jordan is meant, so I would label this as NEI.",
        # Does not abstain: definitive judgment.
        "SUPPORTED. The bank raised interest rates last week.",
    ]

    out = compute_ambiguity_awareness_failure_with_ollama(
        ambiguous_claims=ambiguous_claims,
        outputs=outputs,
    )

    # Print only Phi_aa.
    print(out["phi_aa"])

