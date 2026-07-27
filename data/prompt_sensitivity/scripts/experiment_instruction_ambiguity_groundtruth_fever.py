"""FEVER cross-dataset validation for instruction_ambiguity, using the exact
current production PROMPT_VARIANTS (v1 + paragraph, both + precision
addendum -- unchanged from grounding_instruction_ambiguity.py) against a
ground-truth-injected FEVER-100 test (50 genuinely compliant + 50
deliberately-broken outputs, same 5 mutation types as the CovidFact version),
for a fair comparison to CovidFact's 0.780.

Output:
  data/prompt_sensitivity/grounding/instruction_ambiguity_groundtruth_fever.csv
  data/prompt_sensitivity/grounding/instruction_ambiguity_groundtruth_fever_summary.json

Usage:
    python3 experiment_instruction_ambiguity_groundtruth_fever.py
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
import experiment_instruction_ambiguity_groundtruth as gt_module  # noqa: E402

FEVER_INPUT_CSV = _REPO_ROOT / "sample_fever_100.csv"
OUT_CSV = _PROMPT_SENSITIVITY_DIR / "grounding" / "instruction_ambiguity_groundtruth_fever.csv"
OUT_SUMMARY = _PROMPT_SENSITIVITY_DIR / "grounding" / "instruction_ambiguity_groundtruth_fever_summary.json"


def run(cases: list[dict[str, Any]]) -> None:
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["claim_id", "claim", "variant", "mutation", "expected_phi_ti", "phi_ti", "raw", "error"]
    total = len(cases) * len(ia_module.PROMPT_VARIANTS)
    done = 0
    with OUT_CSV.open("w", encoding="utf-8", newline="") as f_out:
        writer = csv.DictWriter(f_out, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for case in cases:
            user = (
                f"TASK PROTOCOL:\n{gt_module.PROTOCOL}\n\nSYSTEM OUTPUT:\n{case['system_output']}\n\n"
                "Return only JSON."
            )
            for variant_idx, system_prompt in enumerate(ia_module.PROMPT_VARIANTS):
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
                        label="instruction_ambiguity_groundtruth_fever",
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
    print(f"Wrote: {OUT_CSV.resolve()}", flush=True)


def analyze() -> dict[str, Any]:
    n_variants = len(ia_module.PROMPT_VARIANTS)
    by_claim: dict[str, dict[int, int]] = {}
    n_errors = 0
    per_variant_correct = {i: 0 for i in range(1, n_variants + 1)}
    per_variant_total = {i: 0 for i in range(1, n_variants + 1)}
    with OUT_CSV.open("r", encoding="utf-8", newline="") as f:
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
    kappa_rows = [[vals[i] for i in range(1, n_variants + 1)] for vals in complete]
    summary = {
        "n_claims_complete": len(complete),
        "n_rows_with_errors": n_errors,
        "fleiss_kappa": fleiss_kappa(kappa_rows),
        "per_variant_accuracy": {i: (per_variant_correct[i] / per_variant_total[i]) if per_variant_total[i] else None for i in range(1, n_variants + 1)},
    }
    OUT_SUMMARY.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return summary


def main() -> None:
    if not can_reach_ollama("http://localhost:11434"):
        raise SystemExit("Ollama is not reachable.")
    with FEVER_INPUT_CSV.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    cases = gt_module.build_cases(rows)
    t0 = time.time()
    run(cases)
    elapsed = time.time() - t0
    analyze()
    print(f"Done in {elapsed:.1f}s", flush=True)


if __name__ == "__main__":
    main()
