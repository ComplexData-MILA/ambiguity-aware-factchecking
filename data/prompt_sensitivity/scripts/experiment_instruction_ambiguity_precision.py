"""Targeted fix for instruction_ambiguity, tested on the ground-truth-injected
set (real compliant/broken cases -- not the degenerate original test).

Diagnosis, broken down by mutation type (v1=true original, v3=checklist,
the current kept pair):
  none (compliant):          v1=69% v3=67% accurate -- ~1/3 false-positive rate, shared weakness
  missing_analysis:          v1=100% v3=100%
  missing_veracity_score:    v1=25% v3=38% -- BOTH badly miss this, shared blind spot
  invalid_json:              v1=100% v3=100%
  out_of_range_score:        v1=100% v3=80%
  non_numeric_label:         v1=100% v3=56% -- v3-specific weakness

Unlike the subjective reasoning-quality metrics (where adding exception
clauses backfired -- see RESULTS.md), this is a mechanical, objectively
checkable task (is this valid JSON with 2 named fields and a numeric score
in range?), so more explicit/precise criteria plus worked examples are
tested here rather than ruled out by analogy.

Fix: make each required-field check and the score's type/range check
explicit by name, and add worked examples covering (a) a long,
quote/citation-heavy analysis field that is still compliant (targeting the
~31% false-positive rate on clean cases) and (b) each mutation type.

Output:
  data/prompt_sensitivity/grounding/instruction_ambiguity_precision.csv
  data/prompt_sensitivity/grounding/instruction_ambiguity_precision_summary.json

Usage:
    python3 experiment_instruction_ambiguity_precision.py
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
import grounding_instruction_ambiguity as ia_module  # noqa: E402
sys.path.insert(0, str(_SCRIPTS_DIR))
import experiment_instruction_ambiguity_groundtruth as gt_module  # noqa: E402

PRECISION_ADDENDUM = (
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

VARIANTS = [v + PRECISION_ADDENDUM for v in ia_module.PROMPT_VARIANTS]


def run(cases: list[dict[str, Any]]) -> Path:
    out_path = _PROMPT_SENSITIVITY_DIR / "grounding" / "instruction_ambiguity_precision.csv"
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
                        label="instruction_ambiguity_precision",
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
    acc_by_mutation: dict[str, dict[int, list[int]]] = {}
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
            correct = int(pred == expected)
            per_variant_correct[v] += correct
            acc_by_mutation.setdefault(row["mutation"], {i: [] for i in range(1, n_variants + 1)})[v].append(correct)

    complete = [vals for vals in by_claim.values() if len(vals) == n_variants]
    kappa_rows = [[vals[i] for i in range(1, n_variants + 1)] for vals in complete]

    return {
        "n_claims_complete": len(complete),
        "n_rows_with_errors": n_errors,
        "fleiss_kappa_all": fleiss_kappa(kappa_rows),
        "per_variant_accuracy": {i: (per_variant_correct[i] / per_variant_total[i]) if per_variant_total[i] else None for i in range(1, n_variants + 1)},
        "accuracy_by_mutation": {
            m: {i: (sum(xs) / len(xs) if xs else None) for i, xs in d.items()} for m, d in acc_by_mutation.items()
        },
    }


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
    summary_path = _PROMPT_SENSITIVITY_DIR / "grounding" / "instruction_ambiguity_precision_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"Done in {elapsed:.1f}s. Wrote: {summary_path.resolve()}", flush=True)


if __name__ == "__main__":
    main()
