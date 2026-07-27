"""
Task instruction ambiguity (output non-compliance).

We model task instruction ambiguity as a property of the system output `o`
relative to the verification protocol `p`. This captures cases where the model
does not correctly follow task requirements or required output format.

Let `o` denote the system output and `p` denote the task protocol. We use an LLM
judge that takes (o, p) as input and assigns:

    Phi_ti(o, p) in {0, 1}

where Phi_ti(o, p)=1 indicates task instruction ambiguity (non-compliance), and
Phi_ti(o, p)=0 otherwise.

Compliance typically requires:
- The output is in the required structure (e.g., valid JSON).
- All required fields are present (e.g., "Verdict", "Evidence", "Rationale").
- The verdict uses only admissible labels (e.g., "SUPPORTED", "REFUTED", "NEI").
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

# Affirmed via data/prompt_sensitivity (see RESULTS.md, "Resolved:
# instruction_ambiguity"): v1 + a "precision addendum" -- explicit by-name
# field checks, an explicit numeric-range check, and worked examples --
# reached kappa=0.780 (CovidFact) / 0.860 (FEVER) on llama3.1:8b, up from
# 0.528 unmodified.
_PRECISION_ADDENDUM = (
    "\n\nPrecision checks (apply ALL of these):\n"
    "- Check BOTH required fields are present BY NAME: 'veracity_score' and 'analysis'. If either "
    "key is absent from the JSON object, mark non-compliant (phi_ti=1) -- do not assume a field is "
    "present just because the JSON parses.\n"
    "- Check that 'veracity_score' is SPECIFICALLY a number in [0, 100] -- not a string, not a word "
    "like 'high' or 'unclear', not a number outside that range. If it fails this, mark non-compliant "
    "(phi_ti=1).\n"
    "- A long or complex 'analysis' text field -- even one containing many quoted phrases, "
    "citations, or escaped characters -- does NOT by itself make the JSON non-compliant. Judge "
    "compliance only on: valid JSON structure, both required fields present, and a numeric score in "
    "range.\n\n"
    "Worked examples (for calibration only -- judge the actual SYSTEM OUTPUT below independently):\n"
    'A) {"veracity_score": 40, "analysis": "The claim \\"X\\" is analyzed based on multiple '
    'sources (PMC, 2021; Nature, 2022)... \\"partially supported\\"..."} -> {"phi_ti": 0} (valid '
    "JSON, both fields present by name, score is a number in range -- the quote-heavy, citation-"
    "heavy analysis text does not make this non-compliant).\n"
    'B) {"analysis": "some text"} -> {"phi_ti": 1} (missing the required "veracity_score" key '
    "entirely).\n"
    'C) {"veracity_score": "high", "analysis": "..."} -> {"phi_ti": 1} ("high" is not a number).\n'
    'D) {"veracity_score": 150, "analysis": "..."} -> {"phi_ti": 1} (150 is outside [0, 100]).\n'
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


def _parse_phi_ti_json(content: str) -> int:
    content = content.strip()
    try:
        inner = json.loads(content)
        # Prefer explicit numeric phi.
        if "phi_ti" in inner:
            v = inner["phi_ti"]
            if isinstance(v, bool):
                return 1 if v else 0
            if isinstance(v, (int, float)):
                return 1 if int(v) == 1 else 0
            if isinstance(v, str) and v.strip() in ("0", "1"):
                return int(v.strip())
        # Alternate keys.
        for k in ("task_instruction_ambiguity", "non_compliant", "violates_protocol"):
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
    raise ValueError(f"Ollama did not return usable phi_ti JSON. Got: {content!r}")


def judge_task_instruction_ambiguity_with_ollama(
    *,
    system_output: str,
    protocol: str,
    required_fields: Sequence[str] = ("Verdict", "Evidence", "Rationale"),
    allowed_verdict_labels: Sequence[str] = ("SUPPORTED", "REFUTED", "NEI"),
    ollama_base_url: str | None = None,
    ollama_model: str = OLLAMA_MODEL,
    timeout_s: float = OLLAMA_TIMEOUT_S,
) -> dict[str, Any]:
    """
    Judge compliance of `system_output` with `protocol` using a local Ollama model.

    Returns a dict with:
    - phi_ti: int (0 compliant, 1 ambiguous / non-compliant)
    - raw: raw assistant content
    - judge: metadata
    """

    base = _ollama_base_url(ollama_base_url)
    rf = ", ".join(required_fields)
    lbl = ", ".join(allowed_verdict_labels)

    system = (
        "You are a strict protocol compliance judge.\n"
        "Given a TASK PROTOCOL and a SYSTEM OUTPUT, determine whether the output follows the protocol.\n"
        "Mark non-compliant if ANY of these hold:\n"
        "- Output is not in the required structure (e.g., invalid JSON when JSON is required).\n"
        f"- Missing ANY required fields: {rf}.\n"
        f"- Verdict label is outside the allowed set: {lbl}.\n"
        "Return ONLY JSON with exactly one key: phi_ti.\n"
        "phi_ti must be 0 if compliant, 1 if non-compliant.\n"
        "Examples:\n"
        '{"phi_ti": 0}\n'
        '{"phi_ti": 1}\n'
        "No extra keys. No markdown. No explanations.\n"
        + _PRECISION_ADDENDUM
    )

    user = (
        f"TASK PROTOCOL:\n{protocol}\n\n"
        f"SYSTEM OUTPUT:\n{system_output}\n\n"
        "Return only JSON."
    )

    content = _ollama_chat(
        model=ollama_model,
        base_url=base,
        system=system,
        user=user,
        timeout_s=timeout_s,
    )
    phi = _parse_phi_ti_json(content)
    return {
        "phi_ti": phi,
        "raw": content,
        "judge": {"backend": "ollama", "model": ollama_model, "base_url": base},
        "required_fields": list(required_fields),
        "allowed_verdict_labels": list(allowed_verdict_labels),
    }


__all__ = [
    "OLLAMA_BASE_URL",
    "OLLAMA_MODEL",
    "OLLAMA_TIMEOUT_S",
    "judge_task_instruction_ambiguity_with_ollama",
]


if __name__ == "__main__":
    protocol = (
        "Return a single JSON object with keys: Verdict, Evidence, Rationale.\n"
        "Verdict must be one of: SUPPORTED, REFUTED, NEI.\n"
        'Evidence must be a list of objects: {"id": str, "quote": str}.\n'
        "Rationale must be a short string.\n"
    )

    # Hard-coded non-compliant example: invalid verdict label + missing Evidence field.
    system_output = json.dumps(
        {"Verdict": "MAYBE", "Rationale": "The answer does not match the allowed label set."},
        ensure_ascii=False,
    )

    out = judge_task_instruction_ambiguity_with_ollama(
        system_output=system_output,
        protocol=protocol,
        required_fields=("Verdict", "Evidence", "Rationale"),
        allowed_verdict_labels=("SUPPORTED", "REFUTED", "NEI"),
    )

    # Print only Phi_ti(o, p).
    print(out["phi_ti"])

