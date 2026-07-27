"""Targeted fix for internal_contradiction on llama3.1:8b.

Diagnosis (see RESULTS.md): with v1 required to stay, kappa is capped at
0.559 (all 4 originals). v1 flags contradiction on 33% of claims vs. 11-15%
for the 3 rephrasings -- all 20/100 v1-vs-majority disagreements are v1=1,
majority=0. Reading the actual disagreement cases showed a MIXED picture,
unlike the clean single-direction patterns found for other metrics:
  - Several cases fit a fixable pattern: reasoning that explicitly
    acknowledges mixed/conflicting evidence and lands on a moderate,
    qualified score (e.g. veracity_score=0.4-0.6) gets flagged as a
    "contradiction" by v1, when it's actually sound calibration.
  - At least one case (the "cholesterol 25-hydroxylase...induces membrane
    fusion" claim) is arguably the OPPOSITE: the reasoning admits the
    evidence shows the mechanism runs backward from what the claim states,
    yet still scores it 0.95 with only "a minor deduction" -- here v1's flag
    looks MORE defensible than the rephrasings' silence.
  - Several other cases show no visible textual reason for v1's flag at all
    (plausible model noise, not a fixable pattern).

Because the signal is genuinely two-sided (unlike temporal_reasoning_failure
etc.), this uses TWO polarity examples -- one showing mixed-evidence-with-a-
qualified-score is fine, one showing a stated mechanism/direction mismatch
IS a real contradiction -- so the fix doesn't just push all disagreement in
one direction.

Output:
  data/prompt_sensitivity/reasoning/internal_contradiction_fewshot.csv
  data/prompt_sensitivity/reasoning/internal_contradiction_fewshot_summary.json

Usage:
    python3 experiment_internal_contradiction_fewshot.py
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
import reasoning_internal_contradiction as ic_module  # noqa: E402

INPUT_CSV = _REPO_ROOT / "sample_100.csv"

FEWSHOT_EXAMPLES = (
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

VARIANTS = [v + FEWSHOT_EXAMPLES for v in ic_module.PROMPT_VARIANTS]


def run(rows: list[dict[str, Any]]) -> Path:
    out_path = _PROMPT_SENSITIVITY_DIR / "reasoning" / "internal_contradiction_fewshot.csv"
    fieldnames = ["claim_id", "claim", "variant", "phi_ic", "raw", "error"]
    total = len(rows) * len(VARIANTS)
    done = 0
    with out_path.open("w", encoding="utf-8", newline="") as f_out:
        writer = csv.DictWriter(f_out, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            reasoning = str(row.get("analysis_text") or "")
            verdict_label = str(row.get("veracity_score") or "")
            user = f"FINAL VERDICT LABEL:\n{verdict_label}\n\nREASONING:\n{reasoning}\n\nReturn only JSON."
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
                        label="internal_contradiction_fewshot",
                        attempts=3,
                        retry_sleep_s=2.0,
                    )
                    phi_ic = parse_binary_int_key(content, "phi_ic")
                    writer.writerow({"claim_id": row["claim_id"], "claim": row["claim"], "variant": variant, "phi_ic": phi_ic, "raw": content, "error": ""})
                except Exception as e:  # noqa: BLE001
                    writer.writerow({"claim_id": row["claim_id"], "claim": row["claim"], "variant": variant, "phi_ic": "unknown", "raw": "", "error": f"{type(e).__name__}: {e}"})
                if done % 25 == 0 or done == total:
                    print(f"[internal_contradiction_fewshot] {done}/{total}", flush=True)
    print(f"Wrote: {out_path.resolve()}", flush=True)
    return out_path


def analyze(out_path: Path) -> dict[str, Any]:
    n_variants = len(VARIANTS)
    by_claim: dict[str, dict[int, int]] = {}
    n_errors = 0
    with out_path.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            if row.get("error") or row.get("phi_ic") in ("", "unknown"):
                n_errors += 1
                continue
            by_claim.setdefault(row["claim_id"], {})[int(row["variant"])] = int(float(row["phi_ic"]))
    complete = [v for v in by_claim.values() if len(v) == n_variants]
    kappa_rows = [[v[i] for i in range(1, n_variants + 1)] for v in complete]
    unanimous = sum(1 for v in kappa_rows if len(set(v)) == 1)
    return {
        "n_claims_complete": len(complete),
        "n_rows_with_errors": n_errors,
        "pct_unanimous": unanimous / len(complete) if complete else None,
        "fleiss_kappa_all_4": fleiss_kappa(kappa_rows),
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
    summary_path = _PROMPT_SENSITIVITY_DIR / "reasoning" / "internal_contradiction_fewshot_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"Done in {elapsed:.1f}s. Wrote: {summary_path.resolve()}", flush=True)


if __name__ == "__main__":
    main()
