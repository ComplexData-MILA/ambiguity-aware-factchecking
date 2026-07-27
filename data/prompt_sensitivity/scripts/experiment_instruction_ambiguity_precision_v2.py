"""Follow-up to experiment_instruction_ambiguity_precision.py.

That test found v1 (true original) + precision addendum alone reaches 94%
accuracy on the ground-truth set (up from 76%) -- but pairing it with the
checklist variant (also + addendum) collapsed to 52.5%: the checklist
variant, under this addendum, sometimes echoed the input SYSTEM OUTPUT JSON
back verbatim instead of returning {"phi_ti": ...} (all 20 error rows were
this exact failure, only on the checklist variant) -- likely the worked
examples block (which contains JSON snippets shaped like SYSTEM OUTPUT)
confusing the checklist's weaker closing anchor specifically.

This tests the SAME precision addendum paired with the two variants that
were dropped earlier in the project (paragraph style, question-first style)
instead of the checklist, to find a v1-compatible partner that doesn't
collapse.

Output:
  data/prompt_sensitivity/grounding/instruction_ambiguity_precision_v2.csv
  data/prompt_sensitivity/grounding/instruction_ambiguity_precision_v2_summary.json

Usage:
    python3 experiment_instruction_ambiguity_precision_v2.py
"""

from __future__ import annotations

import csv
import json
import sys
import time
from pathlib import Path
from typing import Any

try:
    csv.field_size_limit(sys.maxsize)
except OverflowError:
    csv.field_size_limit(2**31 - 1)

_SCRIPTS_DIR = Path(__file__).resolve().parent
_PROMPT_SENSITIVITY_DIR = _SCRIPTS_DIR.parent
_REPO_ROOT = _PROMPT_SENSITIVITY_DIR.parent.parent
for _p in (str(_SCRIPTS_DIR), str(_REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from ollama_common import (  # noqa: E402
    OLLAMA_MODEL,
    OLLAMA_TIMEOUT_S,
    call_with_retries,
    can_reach_ollama,
    ollama_chat,
    parse_binary_int_key,
)

sys.path.insert(0, str(_SCRIPTS_DIR / "metrics"))
from analyze_consistency import fleiss_kappa  # noqa: E402
from grounding_instruction_ambiguity import REQUIRED_FIELDS_STR, ALLOWED_LABELS  # noqa: E402
sys.path.insert(0, str(_SCRIPTS_DIR))
import experiment_instruction_ambiguity_groundtruth as gt_module  # noqa: E402
from experiment_instruction_ambiguity_precision import PRECISION_ADDENDUM  # noqa: E402

TRUE_V1 = (
    "You are a strict protocol compliance judge.\n"
    "Given a TASK PROTOCOL and a SYSTEM OUTPUT, determine whether the output follows the protocol.\n"
    "Mark non-compliant if ANY of these hold:\n"
    "- Output is not in the required structure (e.g., invalid JSON when JSON is required).\n"
    f"- Missing ANY required fields: {REQUIRED_FIELDS_STR}.\n"
    f"- Verdict label is outside the allowed set: {ALLOWED_LABELS}.\n"
    "Return ONLY JSON with exactly one key: phi_ti.\n"
    "phi_ti must be 0 if compliant, 1 if non-compliant.\n"
    "Examples:\n"
    '{"phi_ti": 0}\n'
    '{"phi_ti": 1}\n'
    "No extra keys. No markdown. No explanations.\n"
)

PARAGRAPH_ORIGINAL = (
    "Act as a compliance auditor for a fact-checking protocol. You will receive the TASK "
    "PROTOCOL that defines the required output, and the SYSTEM OUTPUT that was actually "
    "produced. Judge the output non-compliant (phi_ti = 1) if it fails to use the required "
    "structure (for example, it is not valid JSON when JSON was required), if it omits any "
    f"of the required fields ({REQUIRED_FIELDS_STR}), or if its verdict label falls outside "
    f"the allowed set ({ALLOWED_LABELS}). Otherwise judge it compliant (phi_ti = 0). Respond "
    "with JSON only, containing exactly the single key phi_ti set to 0 or 1 — no other keys, "
    "no markdown, no explanation.\n"
)

QUESTION_FIRST_ORIGINAL = (
    "You are auditing whether a SYSTEM OUTPUT complies with a TASK PROTOCOL.\n"
    "Question: is the output non-compliant?\n"
    "Answer 1 (non-compliant) if the output's structure is invalid (e.g. malformed JSON when "
    f"JSON is required), OR any required field is missing ({REQUIRED_FIELDS_STR}), OR the "
    f"verdict label is outside the allowed set ({ALLOWED_LABELS}).\n"
    "Answer 0 (compliant) otherwise.\n"
    'Reply with only: {"phi_ti": 0} or {"phi_ti": 1} — no extra keys, no markdown, no explanation.\n'
)

VARIANTS = [
    TRUE_V1 + PRECISION_ADDENDUM,
    PARAGRAPH_ORIGINAL + PRECISION_ADDENDUM,
    QUESTION_FIRST_ORIGINAL + PRECISION_ADDENDUM,
]


def run(cases: list[dict[str, Any]]) -> Path:
    out_path = _PROMPT_SENSITIVITY_DIR / "grounding" / "instruction_ambiguity_precision_v2.csv"
    fieldnames = ["claim_id", "claim", "variant", "mutation", "expected_phi_ti", "phi_ti", "raw", "error"]
    total = len(cases) * len(VARIANTS)
    done = 0
    with out_path.open("w", encoding="utf-8", newline="") as f_out:
        writer = csv.DictWriter(f_out, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for case in cases:
            user = (
                f"TASK PROTOCOL:\n{gt_module.PROTOCOL}\n\n"
                f"SYSTEM OUTPUT:\n{case['system_output']}\n\nReturn only JSON."
            )
            for variant_idx, system_prompt in enumerate(VARIANTS):
                variant = str(variant_idx + 1)
                done += 1
                try:
                    content = call_with_retries(
                        lambda: ollama_chat(
                            system=system_prompt,
                            user=user,
                            model=OLLAMA_MODEL,
                            base_url=None,
                            timeout_s=OLLAMA_TIMEOUT_S,
                        ),
                        label="instruction_ambiguity_precision_v2",
                        attempts=3,
                        retry_sleep_s=2.0,
                    )
                    phi_ti = parse_binary_int_key(content, "phi_ti")
                    writer.writerow(
                        {"claim_id": case["claim_id"], "claim": case["claim"], "variant": variant, "mutation": case["mutation"], "expected_phi_ti": case["expected_phi_ti"], "phi_ti": phi_ti, "raw": content, "error": ""}
                    )
                except Exception as e:  # noqa: BLE001
                    writer.writerow(
                        {"claim_id": case["claim_id"], "claim": case["claim"], "variant": variant, "mutation": case["mutation"], "expected_phi_ti": case["expected_phi_ti"], "phi_ti": "unknown", "raw": "", "error": f"{type(e).__name__}: {e}"}
                    )
                if done % 25 == 0 or done == total:
                    print(f"[{done}/{total}]", flush=True)
    print(f"Wrote: {out_path.resolve()}", flush=True)
    return out_path


def analyze(out_path: Path) -> dict[str, Any]:
    n_variants = len(VARIANTS)
    by_claim: dict[str, dict[int, int]] = {}
    n_errors = 0
    per_variant_correct = {i: 0 for i in range(1, n_variants + 1)}
    per_variant_total = {i: 0 for i in range(1, n_variants + 1)}
    with out_path.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            v = int(row["variant"])
            if row.get("error") or row.get("phi_ti") in ("", "unknown"):
                n_errors += 1
                continue
            pred = int(row["phi_ti"])
            expected = int(row["expected_phi_ti"])
            by_claim.setdefault(row["claim_id"], {})[v] = pred
            per_variant_total[v] += 1
            per_variant_correct[v] += int(pred == expected)

    complete = [vals for vals in by_claim.values() if len(vals) == n_variants]
    results = {"n_claims_complete": len(complete), "n_rows_with_errors": n_errors,
               "per_variant_accuracy": {i: (per_variant_correct[i] / per_variant_total[i]) if per_variant_total[i] else None for i in range(1, n_variants + 1)}}
    import itertools
    for k in range(2, n_variants + 1):
        for combo in itertools.combinations(range(1, n_variants + 1), k):
            if 1 not in combo:
                continue
            rows = [[vals[i] for i in combo] for vals in complete]
            results[f"kappa{combo}"] = fleiss_kappa(rows)
    return results


def main() -> None:
    if not can_reach_ollama("http://localhost:11434"):
        raise SystemExit("Ollama is not reachable.")
    with gt_module.INPUT_CSV.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    cases = gt_module.build_cases(rows)

    t0 = time.time()
    out_path = run(cases)
    elapsed = time.time() - t0
    summary = analyze(out_path)
    summary_path = _PROMPT_SENSITIVITY_DIR / "grounding" / "instruction_ambiguity_precision_v2_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"Done in {elapsed:.1f}s. Wrote: {summary_path.resolve()}", flush=True)


if __name__ == "__main__":
    main()
