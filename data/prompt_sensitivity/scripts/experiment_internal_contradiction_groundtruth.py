"""Ground-truth-injected accuracy test for internal_contradiction.

Why this exists (see RESULTS.md, metrics/reasoning_internal_contradiction.py):
the multi-variant Fleiss'-kappa framework used for every other metric doesn't
fit phi_ic well -- it's a binary judgment on a naturally sparse positive
class (2-33% depending on model/dataset), so kappa is volatile at that
prevalence no matter how the prompt is worded (confirmed with a real 3-way
pairwise test on gemma2:9b/FEVER: every pairing unstable, none clearing 0.6).

Per explicit user decision, this metric is validated differently: build a
test set with REAL ground-truth contradiction/no-contradiction labels
(half genuine original reasoning, assumed non-contradictory; half the same
reasoning with a deliberately injected, unambiguous self-contradiction or
verdict mismatch appended), then measure accuracy against that known label.
Accuracy is meaningful at any prevalence, unlike kappa.

Also tests whether the single production prompt (v1) is fragile to *minor*
wording changes: two word-level rewordings of the exact same v1 text (same
structure, same criteria, same few-shot examples -- only individual words
swapped for synonyms) are scored against the same ground truth, so we can
tell if small phrasing perturbation moves accuracy much.

Output:
  data/prompt_sensitivity/reasoning/internal_contradiction_groundtruth.csv
  data/prompt_sensitivity/reasoning/internal_contradiction_groundtruth_summary.json

Usage:
    python3 experiment_internal_contradiction_groundtruth.py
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
from analyze_consistency import fleiss_kappa  # noqa: E402
import reasoning_internal_contradiction as ic_module  # noqa: E402

INPUT_CSV = _REPO_ROOT / "sample_100.csv"
OUT_CSV = _PROMPT_SENSITIVITY_DIR / "reasoning" / "internal_contradiction_groundtruth.csv"
OUT_SUMMARY = _PROMPT_SENSITIVITY_DIR / "reasoning" / "internal_contradiction_groundtruth_summary.json"

# v1: true original prompt, unchanged (kept hardcoded here, independent of
# metrics/reasoning_internal_contradiction.py, since that module's sole
# PROMPT_VARIANTS entry is now V2_REWORD_B below -- the winner of this exact
# comparison. This harness intentionally stays a fixed, honest 3-way record.
_FEWSHOT = ic_module._FEWSHOT_EXAMPLES  # noqa: SLF001
V1 = (
    "You are a strict self-consistency judge for fact-checking outputs.\n"
    "Given REASONING and a FINAL VERDICT LABEL, determine if there is an internal contradiction.\n"
    "Return phi_ic=1 if EITHER:\n"
    "- The reasoning contains contradictory statements (incompatible claims presented as true).\n"
    "- The reasoning does not support (or conflicts with) the final verdict label.\n"
    "Return phi_ic=0 otherwise.\n"
    "Return ONLY JSON with exactly one key: phi_ic.\n"
    "phi_ic must be 0 or 1.\n"
    "Examples:\n"
    '{"phi_ic": 0}\n'
    '{"phi_ic": 1}\n'
    "No extra keys. No markdown. No explanations."
    + _FEWSHOT
)

# v2: word-level reword of v1 only -- same sentence order, same criteria, same
# few-shot examples, individual words swapped for synonyms.
V2_REWORD_A = (
    "You are a careful self-consistency evaluator for fact-checking outputs.\n"
    "Given REASONING and a FINAL VERDICT LABEL, decide if there is an internal contradiction.\n"
    "Return phi_ic=1 if EITHER:\n"
    "- The reasoning contains statements that contradict one another (mutually incompatible claims "
    "asserted as true).\n"
    "- The reasoning fails to support (or is inconsistent with) the final verdict label.\n"
    "Return phi_ic=0 otherwise.\n"
    "Return ONLY JSON with exactly one key: phi_ic.\n"
    "phi_ic must be 0 or 1.\n"
    "Examples:\n"
    '{"phi_ic": 0}\n'
    '{"phi_ic": 1}\n'
    "No extra keys. No markdown. No explanations."
    + _FEWSHOT
)
# v3: a second, independent word-level reword of v1.
V2_REWORD_B = (
    "You act as a strict self-consistency judge for fact-checking outputs.\n"
    "You will be given REASONING and a FINAL VERDICT LABEL; determine whether an internal "
    "contradiction is present.\n"
    "Set phi_ic=1 if ANY of the following hold:\n"
    "- The reasoning includes contradictory statements (incompatible claims both presented as true).\n"
    "- The reasoning does not back up (or is at odds with) the final verdict label.\n"
    "Set phi_ic=0 in all other cases.\n"
    "Return ONLY JSON with exactly one key: phi_ic.\n"
    "phi_ic must be 0 or 1.\n"
    "Examples:\n"
    '{"phi_ic": 0}\n'
    '{"phi_ic": 1}\n'
    "No extra keys. No markdown. No explanations."
    + _FEWSHOT
)

PROMPT_VARIANTS = [V1, V2_REWORD_A, V2_REWORD_B]

MUTATIONS = ["opposite_conclusion", "internal_flip", "mechanism_reversal", "numeric_contradiction"]


def _protocol_score(raw: str) -> float:
    try:
        return float(raw)
    except (TypeError, ValueError):
        return 0.5


def opposite_conclusion(reasoning: str, score: float) -> str:
    if score >= 0.5:
        addition = (
            " However, closer reading of the evidence indicates the opposite: the claim is not "
            "actually supported by the sources cited above."
        )
    else:
        addition = (
            " However, closer reading of the evidence indicates the opposite: the claim is in fact "
            "well supported by the sources cited above, contrary to the conclusion above."
        )
    return reasoning + addition


def internal_flip(reasoning: str, score: float) -> str:
    return (
        reasoning
        + " The primary source reported no statistically significant effect. In contrast, the same "
        "primary source reported a statistically significant effect, consistent with the analysis above."
    )


def mechanism_reversal(reasoning: str, score: float) -> str:
    return (
        reasoning
        + " The mechanism described above is understood to operate in exactly the opposite "
        "direction from what is stated, though this is treated as a minor detail that does not "
        "change the overall assessment."
    )


def numeric_contradiction(reasoning: str, score: float) -> str:
    return (
        reasoning
        + " The relevant rate was reported as 42%. Elsewhere in the same analysis, the identical "
        "rate is instead cited as 81%, with no explanation for the discrepancy."
    )


_MUTATORS = {
    "opposite_conclusion": opposite_conclusion,
    "internal_flip": internal_flip,
    "mechanism_reversal": mechanism_reversal,
    "numeric_contradiction": numeric_contradiction,
}


def build_cases(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    cases = []
    for i, row in enumerate(rows):
        reasoning = str(row.get("analysis_text") or "")
        veracity_raw = str(row.get("veracity_score") or "")
        score = _protocol_score(veracity_raw)
        if i % 2 == 0:
            reasoning_out = reasoning
            expected = 0
            mutation = "none"
        else:
            mutation = MUTATIONS[(i // 2) % len(MUTATIONS)]
            reasoning_out = _MUTATORS[mutation](reasoning, score)
            expected = 1
        cases.append(
            {
                "claim_id": row.get("claim_id", ""),
                "claim": row.get("claim", ""),
                "veracity_score": veracity_raw,
                "reasoning": reasoning_out,
                "expected_phi_ic": expected,
                "mutation": mutation,
            }
        )
    return cases


def run(cases: list[dict[str, Any]], *, model: str, out_csv: Path) -> None:
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["claim_id", "claim", "variant", "mutation", "expected_phi_ic", "phi_ic", "raw", "error"]
    total = len(cases) * len(PROMPT_VARIANTS)
    done = 0
    with out_csv.open("w", encoding="utf-8", newline="") as f_out:
        writer = csv.DictWriter(f_out, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for case in cases:
            user = (
                f"FINAL VERDICT LABEL:\n{case['veracity_score']}\n\nREASONING:\n{case['reasoning']}\n\n"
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
                            model=model,
                            base_url=None,
                            timeout_s=OLLAMA_TIMEOUT_S,
                        ),
                        label="internal_contradiction_groundtruth",
                        attempts=3,
                        retry_sleep_s=2.0,
                    )
                    phi_ic = parse_binary_int_key(content, "phi_ic")
                    writer.writerow(
                        {
                            "claim_id": case["claim_id"],
                            "claim": case["claim"],
                            "variant": variant,
                            "mutation": case["mutation"],
                            "expected_phi_ic": case["expected_phi_ic"],
                            "phi_ic": phi_ic,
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
                            "expected_phi_ic": case["expected_phi_ic"],
                            "phi_ic": "unknown",
                            "raw": "",
                            "error": f"{type(e).__name__}: {e}",
                        }
                    )
                if done % 25 == 0 or done == total:
                    print(f"[{done}/{total}]", flush=True)
    print(f"Wrote: {out_csv.resolve()}", flush=True)


def analyze(out_csv: Path, out_summary: Path) -> dict[str, Any]:
    by_claim: dict[str, dict[int, int]] = {}
    expected_by_claim: dict[str, int] = {}
    per_variant_correct: dict[int, int] = {1: 0, 2: 0, 3: 0}
    per_variant_total: dict[int, int] = {1: 0, 2: 0, 3: 0}
    n_errors = 0
    acc_by_group: dict[str, dict[int, list[int]]] = {
        "compliant": {1: [], 2: [], 3: []},
        "mutated": {1: [], 2: [], 3: []},
    }

    with out_csv.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            cid = row["claim_id"]
            v = int(row["variant"])
            expected_by_claim[cid] = int(row["expected_phi_ic"])
            if row.get("error") or row.get("phi_ic") in ("", "unknown"):
                n_errors += 1
                continue
            pred = int(row["phi_ic"])
            expected = int(row["expected_phi_ic"])
            by_claim.setdefault(cid, {})[v] = pred
            per_variant_total[v] += 1
            correct = int(pred == expected)
            per_variant_correct[v] += correct
            group = "compliant" if row["mutation"] == "none" else "mutated"
            acc_by_group[group][v].append(correct)

    complete = {cid: vals for cid, vals in by_claim.items() if len(vals) == 3}
    kappa_rows = [[vals[1], vals[2], vals[3]] for vals in complete.values()]

    def _rate(xs: list[int]) -> float | None:
        return sum(xs) / len(xs) if xs else None

    summary = {
        "n_claims": len(expected_by_claim),
        "n_compliant": sum(1 for e in expected_by_claim.values() if e == 0),
        "n_mutated": sum(1 for e in expected_by_claim.values() if e == 1),
        "n_rows_with_errors": n_errors,
        "fleiss_kappa_all_3_variants": fleiss_kappa(kappa_rows),
        "per_variant_accuracy_vs_ground_truth": {
            v: (per_variant_correct[v] / per_variant_total[v]) if per_variant_total[v] else None
            for v in (1, 2, 3)
        },
        "per_variant_true_negative_rate_on_compliant": {v: _rate(acc_by_group["compliant"][v]) for v in (1, 2, 3)},
        "per_variant_true_positive_rate_on_mutated": {v: _rate(acc_by_group["mutated"][v]) for v in (1, 2, 3)},
        "variant_key": {"1": "true original v1 (superseded)", "2": "reword A (word-level only)", "3": "reword B (word-level only) -- now production"},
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
    run(cases, model=OLLAMA_MODEL, out_csv=OUT_CSV)
    elapsed = time.time() - t0
    analyze(OUT_CSV, OUT_SUMMARY)
    print(f"Done in {elapsed:.1f}s", flush=True)


if __name__ == "__main__":
    main()
