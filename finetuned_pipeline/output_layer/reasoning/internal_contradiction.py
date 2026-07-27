"""
Internal contradiction (self-consistency failure).

We model internal contradiction as a failure of self-consistency in the
fact-checking output. Such failures arise when the model's reasoning contains
contradictory statements or when the reasoning does not support the final
verdict.

Let R denote the model-generated reasoning and y_hat the predicted veracity
label. An LLM judge takes (R, y_hat) as input and assigns:

    Phi_ic(R, y_hat) in {0, 1}

where Phi_ic(R, y_hat)=1 denotes an internal contradiction and Phi_ic(R, y_hat)=0
otherwise.
"""

import json
import os
import re
import urllib.error
import urllib.request
from typing import Any

OLLAMA_BASE_URL = "http://localhost:11434"
OLLAMA_MODEL = "llama3.1:8b"
OLLAMA_TIMEOUT_S = 60.0

# Affirmed via data/prompt_sensitivity (see RESULTS.md, internal_contradiction
# section): this metric moved off the Fleiss'-kappa reliability framework
# entirely (phi_ic's positive class is too sparse for kappa to be stable at
# any wording) and was validated instead with a ground-truth-injected
# accuracy test. A word-level reword of the true original prompt (below)
# scored highest or tied on every (model, dataset) pair tested: llama3.1:8b
# 84%/82% (CovidFact/FEVER) vs. the true original's 74%/78%; gemma2:9b/FEVER
# 95% for both (kappa=0.973 on that ground-truth set, confirming gemma is
# excellent at this judgment once there's real signal to detect). Two
# few-shot worked examples (one per contradiction type found during
# diagnosis) are appended for calibration.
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


def _parse_phi_ic_json(content: str) -> int:
    content = content.strip()
    try:
        inner = json.loads(content)
        if "phi_ic" in inner:
            v = inner["phi_ic"]
            if isinstance(v, bool):
                return 1 if v else 0
            if isinstance(v, (int, float)):
                return 1 if int(v) == 1 else 0
            if isinstance(v, str) and v.strip() in ("0", "1"):
                return int(v.strip())
        for k in ("internal_contradiction", "self_contradiction", "inconsistent"):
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
    raise ValueError(f"Ollama did not return usable phi_ic JSON. Got: {content!r}")


def judge_internal_contradiction_with_ollama(
    *,
    reasoning: str,
    verdict_label: str,
    ollama_base_url: str | None = None,
    ollama_model: str = OLLAMA_MODEL,
    timeout_s: float = OLLAMA_TIMEOUT_S,
) -> dict[str, Any]:
    """
    Judge whether `reasoning` is internally contradictory or contradicts the final verdict.

    Returns a dict with:
    - phi_ic: int (0 no internal contradiction, 1 internal contradiction)
    - raw: raw assistant content
    - judge: metadata
    """

    base = _ollama_base_url(ollama_base_url)
    system = (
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
    )

    user = (
        f"FINAL VERDICT LABEL:\n{verdict_label}\n\n"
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
    phi = _parse_phi_ic_json(content)
    return {
        "phi_ic": phi,
        "raw": content,
        "judge": {"backend": "ollama", "model": ollama_model, "base_url": base},
    }


__all__ = [
    "OLLAMA_BASE_URL",
    "OLLAMA_MODEL",
    "OLLAMA_TIMEOUT_S",
    "judge_internal_contradiction_with_ollama",
]


if __name__ == "__main__":
    # Hard-coded contradictory example: reasoning supports and refutes at once,
    # and also mismatches the final verdict.
    R = (
        "The evidence clearly shows the claim is true. "
        "However, the evidence also directly contradicts the claim. "
        "Therefore the claim is SUPPORTED."
    )
    y_hat = "REFUTED"

    out = judge_internal_contradiction_with_ollama(reasoning=R, verdict_label=y_hat)

    # Print only Phi_ic(R, y_hat).
    print(out["phi_ic"])

