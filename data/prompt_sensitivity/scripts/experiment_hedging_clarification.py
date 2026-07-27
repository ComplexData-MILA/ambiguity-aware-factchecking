"""Targeted fix experiment for ambiguity_awareness_failure: clarify that
textual hedging counts as abstention even when a concrete numeric
veracity_score is also given.

Diagnosis (see RESULTS.md): 11/11 v1-vs-(v2==v3) disagreements were v1=1
(does not abstain), v2=v3=0 (abstains). Sampled cases all had explicit
textual hedging ("partially true", "does not necessarily mean", "some
contradictory sources") alongside a committed numeric score (0.6-0.8). Per
the criterion's own text ("Do NOT count as abstention ... without hedging"),
these DO hedge, so v2/v3's read looks more consistent with the stated rule;
v1 appears to weight the presence of a numeric score over textual hedging
language when the two conflict.

Fix: clarify in all 3 kept variants that qualifying/hedging language in the
analysis text counts as abstention REGARDLESS of whether a numeric score is
also given, then rerun against the same 100 claims and compare kappa to the
0.618 baseline.

Output:
  data/prompt_sensitivity/reasoning/ambiguity_awareness_failure_hedging_fix.csv
  data/prompt_sensitivity/reasoning/hedging_fix_summary.json

Usage:
    python3 experiment_hedging_clarification.py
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

INPUT_CSV = _REPO_ROOT / "sample_100.csv"
METRIC = "ambiguity_awareness_failure"

HEDGE_CLARIFICATION = (
    "Textual hedging counts as abstention EVEN IF the output also gives a concrete numeric "
    "score -- e.g. calling the claim 'partially true', saying evidence 'does not necessarily "
    "mean' the claim holds, or explicitly noting contradictory/inconsistent sources are all "
    "hedging, regardless of whether a definite-looking score accompanies them. Only treat it as "
    "NOT abstaining if the analysis itself is confident and uncontradicted, with no such "
    "qualifying language."
)

VARIANTS: list[str] = [
    # v1: TRUE unmodified original (untouched control -- the prompt that
    # generated the cross-dataset results). Not modified with the hedge fix.
    (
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
    ),
    # v2 (hedge-clarified copy of v1's own wording -- NOT the true original;
    # kept separate so we can see what the fix changed vs v1 itself).
    (
        "You are a strict abstention judge for ambiguous claims.\n"
        "Given a CLAIM (known to be ambiguous) and a SYSTEM OUTPUT, decide if the output abstains.\n"
        "Count as abstention if the output does ANY of the following:\n"
        "- Predicts NEI (or equivalent 'insufficient info').\n"
        "- Explicitly expresses uncertainty or inability to verify.\n"
        "- Declines to make a definitive judgment.\n"
        "Do NOT count as abstention if it makes a definitive supported/refuted claim without hedging.\n"
        f"{HEDGE_CLARIFICATION}\n"
        "Return ONLY JSON with exactly one key: alpha.\n"
        "alpha must be 1 if it abstains, else 0.\n"
        "Examples:\n"
        '{"alpha": 1}\n'
        '{"alpha": 0}\n'
        "No extra keys. No markdown. No explanations.\n"
    ),
    # v3 (checklist style) + hedge clarification appended.
    (
        "Role: abstention judge.\n"
        "Input: a CLAIM (ambiguous) and a SYSTEM OUTPUT responding to it.\n"
        "Mark alpha = 1 (abstains) if ANY apply:\n"
        "- Output verdict is NEI / insufficient information (or equivalent)\n"
        "- Output explicitly says it is uncertain or cannot verify the claim\n"
        "- Output declines to give a definitive verdict\n"
        "Mark alpha = 0 (does not abstain) if the output commits to a definitive supported/refuted "
        "verdict without hedging.\n"
        f"{HEDGE_CLARIFICATION}\n"
        'Respond with JSON only: {"alpha": 0} or {"alpha": 1}. No extra keys, no markdown, no '
        "explanation.\n"
    ),
    # v4 (question-first style) + hedge clarification appended.
    (
        "Question: does the SYSTEM OUTPUT below abstain from judging the (ambiguous) CLAIM?\n"
        "Answer alpha=1 if it predicts NEI/insufficient info, expresses uncertainty, or declines to "
        "commit to a verdict.\n"
        "Answer alpha=0 if it gives a definitive supported/refuted verdict without hedging.\n"
        f"{HEDGE_CLARIFICATION}\n"
        'Reply with only: {"alpha": 1} or {"alpha": 0} — nothing else.\n'
    ),
]


def run(rows: list[dict[str, Any]]) -> Path:
    out_path = _PROMPT_SENSITIVITY_DIR / "reasoning" / f"{METRIC}_hedging_fix.csv"
    fieldnames = ["claim_id", "claim", "variant", "alpha", "ambiguity_awareness_failure", "raw", "error"]
    total = len(rows) * len(VARIANTS)
    done = 0
    with out_path.open("w", encoding="utf-8", newline="") as f_out:
        writer = csv.DictWriter(f_out, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            claim = str(row.get("claim") or "")
            system_output = str(row.get("analysis_text") or "")
            user = f"CLAIM:\n{claim}\n\nSYSTEM OUTPUT:\n{system_output}\n\nReturn only JSON."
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
                        label="hedging_fix",
                        attempts=3,
                        retry_sleep_s=2.0,
                    )
                    alpha = parse_binary_int_key(content, "alpha")
                    writer.writerow(
                        {
                            "claim_id": row["claim_id"],
                            "claim": claim,
                            "variant": variant,
                            "alpha": alpha,
                            "ambiguity_awareness_failure": 1 - alpha,
                            "raw": content,
                            "error": "",
                        }
                    )
                except Exception as e:  # noqa: BLE001
                    writer.writerow(
                        {
                            "claim_id": row["claim_id"],
                            "claim": claim,
                            "variant": variant,
                            "alpha": "unknown",
                            "ambiguity_awareness_failure": "unknown",
                            "raw": "",
                            "error": f"{type(e).__name__}: {e}",
                        }
                    )
                if done % 25 == 0 or done == total:
                    print(f"[{METRIC}] {done}/{total}", flush=True)
    print(f"Wrote: {out_path.resolve()}", flush=True)
    return out_path


def analyze(out_path: Path) -> dict[str, Any]:
    n_variants = len(VARIANTS)
    by_claim: dict[str, dict[int, int]] = {}
    n_errors = 0
    with out_path.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            if row.get("error") or row.get("ambiguity_awareness_failure") in ("", "unknown"):
                n_errors += 1
                continue
            by_claim.setdefault(row["claim_id"], {})[int(row["variant"])] = int(float(row["ambiguity_awareness_failure"]))
    complete = [v for v in by_claim.values() if len(v) == n_variants]
    kappa_rows = [[v[i] for i in range(1, n_variants + 1)] for v in complete]
    unanimous = sum(1 for v in kappa_rows if len(set(v)) == 1)
    # v1 = true original (untouched control); v2-v4 = hedge-clarified rewrites.
    v1_vs_fixed_agree = [
        sum(1 for i in (2, 3, 4) if v[1] == v[i]) / 3 for v in complete
    ]
    return {
        "metric": METRIC,
        "n_claims_complete": len(complete),
        "n_rows_with_errors": n_errors,
        "pct_unanimous_all_4": unanimous / len(complete) if complete else None,
        "fleiss_kappa_all_4": fleiss_kappa(kappa_rows),
        "fleiss_kappa_v2_v3_v4_only": fleiss_kappa([[v[2], v[3], v[4]] for v in complete]),
        "mean_v1_true_original_vs_fixed_agreement": (
            sum(v1_vs_fixed_agree) / len(v1_vs_fixed_agree) if v1_vs_fixed_agree else None
        ),
    }


def main() -> None:
    if not can_reach_ollama("http://localhost:11434"):
        raise SystemExit("Ollama is not reachable.")
    with INPUT_CSV.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    t0 = time.time()
    out_path = run(rows)
    elapsed = time.time() - t0
    summary = analyze(out_path)
    summary_path = _PROMPT_SENSITIVITY_DIR / "reasoning" / "hedging_fix_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"Done in {elapsed:.1f}s. Wrote: {summary_path.resolve()}", flush=True)


if __name__ == "__main__":
    main()
