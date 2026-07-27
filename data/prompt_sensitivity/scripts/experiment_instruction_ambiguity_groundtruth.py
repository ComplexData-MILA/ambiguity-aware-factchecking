"""Fix for instruction_ambiguity's near-zero Fleiss' kappa (0.051 on the
finalized 3-variant trio -- see RESULTS.md).

Diagnosed root cause: the original prompt-sensitivity harness constructs
SYSTEM OUTPUT deterministically from each row's already-valid
veracity_score/analysis_text, so 100/100 constructed outputs were
protocol-compliant by construction -- there was no real ground-truth
variance for a judge to detect, so all "disagreement" was pure model
hallucination/bias under a degenerate task, which chance-corrected kappa
correctly flagged as ~0.

Fix: build a test set with REAL ground-truth variance -- half the claims get
a deliberately broken SYSTEM OUTPUT (one of 5 protocol violations, matching
the PROTOCOL rules verbatim from grounding_instruction_ambiguity.py), half
stay genuinely compliant. Then measure the 3 kept prompt variants' accuracy
against known ground truth, and Fleiss' kappa across variants (now
meaningful since claims actually differ).

Output:
  data/prompt_sensitivity/grounding/instruction_ambiguity_groundtruth.csv
  data/prompt_sensitivity/grounding/instruction_ambiguity_groundtruth_summary.json

Usage:
    python3 experiment_instruction_ambiguity_groundtruth.py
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
for _p in (str(_SCRIPTS_DIR), str(_SCRIPTS_DIR / "metrics"), str(_REPO_ROOT)):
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
from grounding_instruction_ambiguity import (  # noqa: E402
    ALLOWED_LABELS,
    PROMPT_VARIANTS,
    PROTOCOL,
    REQUIRED_FIELDS_STR,
    _protocol_score,
)
from analyze_consistency import fleiss_kappa  # noqa: E402

INPUT_CSV = _REPO_ROOT / "sample_100.csv"
OUT_CSV = _PROMPT_SENSITIVITY_DIR / "grounding" / "instruction_ambiguity_groundtruth.csv"
OUT_SUMMARY = _PROMPT_SENSITIVITY_DIR / "grounding" / "instruction_ambiguity_groundtruth_summary.json"

MUTATIONS = [
    "missing_analysis",
    "missing_veracity_score",
    "invalid_json",
    "out_of_range_score",
    "non_numeric_label",
]


def compliant_output(row: dict[str, Any]) -> str:
    return json.dumps(
        {
            "veracity_score": _protocol_score(str(row.get("veracity_score", ""))),
            "analysis": str(row.get("analysis_text") or ""),
        },
        ensure_ascii=False,
    )


def mutated_output(row: dict[str, Any], mutation: str) -> str:
    score = _protocol_score(str(row.get("veracity_score", "")))
    analysis = str(row.get("analysis_text") or "")
    if mutation == "missing_analysis":
        return json.dumps({"veracity_score": score}, ensure_ascii=False)
    if mutation == "missing_veracity_score":
        return json.dumps({"analysis": analysis}, ensure_ascii=False)
    if mutation == "invalid_json":
        # Not valid JSON: unquoted keys, trailing comma.
        return f"{{veracity_score: {score}, analysis: '{analysis[:60]}',}}"
    if mutation == "out_of_range_score":
        return json.dumps({"veracity_score": 150, "analysis": analysis}, ensure_ascii=False)
    if mutation == "non_numeric_label":
        return json.dumps({"veracity_score": "high", "analysis": analysis}, ensure_ascii=False)
    raise ValueError(f"unknown mutation: {mutation}")


def build_cases(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    cases = []
    for i, row in enumerate(rows):
        if i % 2 == 0:
            system_output = compliant_output(row)
            expected = 0
            mutation = "none"
        else:
            mutation = MUTATIONS[(i // 2) % len(MUTATIONS)]
            system_output = mutated_output(row, mutation)
            expected = 1
        cases.append(
            {
                "claim_id": row.get("claim_id", ""),
                "claim": row.get("claim", ""),
                "system_output": system_output,
                "expected_phi_ti": expected,
                "mutation": mutation,
            }
        )
    return cases


def run(cases: list[dict[str, Any]]) -> None:
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["claim_id", "claim", "variant", "mutation", "expected_phi_ti", "phi_ti", "raw", "error"]
    total = len(cases) * len(PROMPT_VARIANTS)
    done = 0
    with OUT_CSV.open("w", encoding="utf-8", newline="") as f_out:
        writer = csv.DictWriter(f_out, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for case in cases:
            user = (
                f"TASK PROTOCOL:\n{PROTOCOL}\n\nSYSTEM OUTPUT:\n{case['system_output']}\n\n"
                "Return only JSON."
            )
            for variant_idx, system_prompt in enumerate(PROMPT_VARIANTS):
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
                        label="instruction_ambiguity_groundtruth",
                        attempts=3,
                        retry_sleep_s=2.0,
                    )
                    phi_ti = parse_binary_int_key(content, "phi_ti")
                    writer.writerow(
                        {
                            "claim_id": case["claim_id"],
                            "claim": case["claim"],
                            "variant": variant,
                            "mutation": case["mutation"],
                            "expected_phi_ti": case["expected_phi_ti"],
                            "phi_ti": phi_ti,
                            "raw": content,
                            "error": "",
                        }
                    )
                except Exception as e:  # noqa: BLE001
                    writer.writerow(
                        {
                            "claim_id": case["claim_id"],
                            "claim": case["claim"],
                            "variant": variant,
                            "mutation": case["mutation"],
                            "expected_phi_ti": case["expected_phi_ti"],
                            "phi_ti": "unknown",
                            "raw": "",
                            "error": f"{type(e).__name__}: {e}",
                        }
                    )
                if done % 25 == 0 or done == total:
                    print(f"[{done}/{total}]", flush=True)
    print(f"Wrote: {OUT_CSV.resolve()}", flush=True)


def analyze(out_csv: Path | None = None, out_summary: Path | None = None) -> dict[str, Any]:
    # Bug fix: this used to hardcode 3 variants (stale from before
    # instruction_ambiguity was pruned to 2 production variants), which
    # silently produced all-null summaries once PROMPT_VARIANTS had only 2
    # entries -- now derived dynamically from len(PROMPT_VARIANTS).
    out_csv = out_csv or OUT_CSV
    out_summary = out_summary or OUT_SUMMARY
    n_variants = len(PROMPT_VARIANTS)
    variant_ids = tuple(range(1, n_variants + 1))

    by_claim: dict[str, dict[int, int]] = {}
    expected_by_claim: dict[str, int] = {}
    mutation_by_claim: dict[str, str] = {}
    per_variant_correct: dict[int, int] = {v: 0 for v in variant_ids}
    per_variant_total: dict[int, int] = {v: 0 for v in variant_ids}
    n_errors = 0

    with out_csv.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            cid = row["claim_id"]
            v = int(row["variant"])
            expected_by_claim[cid] = int(row["expected_phi_ti"])
            mutation_by_claim[cid] = row["mutation"]
            if row.get("error") or row.get("phi_ti") in ("", "unknown"):
                n_errors += 1
                continue
            pred = int(row["phi_ti"])
            by_claim.setdefault(cid, {})[v] = pred
            per_variant_total[v] += 1
            if pred == int(row["expected_phi_ti"]):
                per_variant_correct[v] += 1

    complete = {cid: vals for cid, vals in by_claim.items() if len(vals) == n_variants}
    kappa_rows = [[vals[v] for v in variant_ids] for vals in complete.values()]

    # accuracy split by compliant vs mutated
    acc_by_group: dict[str, dict[int, list[int]]] = {
        "compliant": {v: [] for v in variant_ids},
        "mutated": {v: [] for v in variant_ids},
    }
    with out_csv.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            if row.get("error") or row.get("phi_ti") in ("", "unknown"):
                continue
            v = int(row["variant"])
            group = "compliant" if row["mutation"] == "none" else "mutated"
            correct = int(int(row["phi_ti"]) == int(row["expected_phi_ti"]))
            acc_by_group[group][v].append(correct)

    def _rate(xs: list[int]) -> float | None:
        return sum(xs) / len(xs) if xs else None

    summary = {
        "n_claims": len(expected_by_claim),
        "n_compliant": sum(1 for e in expected_by_claim.values() if e == 0),
        "n_mutated": sum(1 for e in expected_by_claim.values() if e == 1),
        "n_rows_with_errors": n_errors,
        f"fleiss_kappa_all_{n_variants}_variants": fleiss_kappa(kappa_rows),
        "per_variant_accuracy_vs_ground_truth": {
            v: (per_variant_correct[v] / per_variant_total[v]) if per_variant_total[v] else None
            for v in variant_ids
        },
        "per_variant_true_negative_rate_on_compliant": {v: _rate(acc_by_group["compliant"][v]) for v in variant_ids},
        "per_variant_true_positive_rate_on_mutated": {v: _rate(acc_by_group["mutated"][v]) for v in variant_ids},
    }
    out_summary.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"Wrote: {out_summary.resolve()}", flush=True)
    return summary


def main() -> None:
    if not can_reach_ollama("http://localhost:11434"):
        raise SystemExit("Ollama is not reachable.")
    with INPUT_CSV.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    cases = build_cases(rows)
    t0 = time.time()
    run(cases)
    elapsed = time.time() - t0
    analyze()
    print(f"Done in {elapsed:.1f}s", flush=True)


if __name__ == "__main__":
    main()
