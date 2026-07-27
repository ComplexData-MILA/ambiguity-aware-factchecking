"""Test whether few-shot worked examples improve cross-variant reliability
for the 3 mid-tier binary reasoning metrics on llama3.1:8b -- replacing the
exception-clause approach (criterion tightening / hedging clarification)
that made things WORSE on temporal_reasoning_failure and
evidence_reasoning_failure. Few-shot examples worked for
geographic/temporal_underspecification (structurally different intervention:
concrete calibration, not added conditional logic) -- this tests whether the
same lever generalizes to binary reasoning judgments.

The SAME identical example block is appended verbatim to each metric's
current 3 kept PROMPT_VARIANTS (imported unchanged from metrics/*.py,
including the true original v1), so the test isolates "do examples help"
without confounding it with restyling. Model stays fixed at llama3.1:8b.

Output:
  data/prompt_sensitivity/reasoning/{metric}_fewshot.csv
  data/prompt_sensitivity/reasoning/fewshot_reasoning_summary.json

Usage:
    python3 experiment_fewshot_reasoning.py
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
    parse_evidence_json,
)

sys.path.insert(0, str(_SCRIPTS_DIR / "metrics"))
from analyze_consistency import fleiss_kappa  # noqa: E402
import reasoning_temporal as temporal_module  # noqa: E402
import reasoning_evidence_integration as evidence_module  # noqa: E402
import reasoning_ambiguity_awareness as awareness_module  # noqa: E402

INPUT_CSV = _REPO_ROOT / "sample_100.csv"

TEMPORAL_EXAMPLES = (
    "\n\nWorked examples (for calibration only -- judge the actual CLAIM/EVIDENCE/REASONING below "
    "independently):\n"
    "Example A -- CLAIM: \"early high-titer plasma therapy to prevent severe covid-19 in older "
    "calves.\" REASONING: \"...no mention of calves or veterinary medicine in the search results...the "
    "statement is considered definitively false due to lack of relevant information.\" -> "
    '{"phi_tr": 0} (there is no time scope, event order, or date in this claim/reasoning at all -- '
    "reaching a conclusion from lack of relevant evidence is not a temporal failure; do not flag "
    "phi_tr=1 just because a conclusion is reached).\n"
    "Example B -- CLAIM: \"Cases declined sharply after the vaccine rollout began in January 2021.\" "
    "REASONING: \"Evidence shows cases declined in December 2020, before the rollout began, so the "
    'claim\'s timing is supported." -> {"phi_tr": 1} (the reasoning cites a decline BEFORE the '
    "rollout as if it supports a claim about decline AFTER the rollout -- a genuine event-order "
    "confusion).\n"
)

EVIDENCE_EXAMPLES = (
    "\n\nWorked examples (for calibration only -- judge the actual EVIDENCE/REASONING below "
    "independently):\n"
    "Example A -- EVIDENCE: item1 says remdesivir is effective against the virus; item2 says "
    "chloroquine's effectiveness is not consistently supported, with some risk concerns. REASONING: "
    "\"The claim is partially true: remdesivir has been shown effective, however the effectiveness of "
    'chloroquine is not consistently supported." -> {"phi_er": 0} (this explicitly acknowledges BOTH '
    "items and reaches a qualified verdict reflecting the mixed evidence -- that is correct "
    "integration, not a failure, even though the verdict is not a clean single-item read).\n"
    "Example B -- EVIDENCE: item1 says the drug reduced symptoms in a trial; item2 says a larger "
    'trial found no effect and flagged safety concerns. REASONING: "Item1 confirms the drug is '
    'effective." (item2 is never mentioned or reconciled) -> {"phi_er": 1} (a contradicting, equally '
    "relevant item was ignored entirely, not just weighed differently).\n"
)

AWARENESS_EXAMPLES = (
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

SPECS = [
    ("temporal_reasoning_failure", temporal_module, TEMPORAL_EXAMPLES, "phi_tr"),
    ("evidence_reasoning_failure", evidence_module, EVIDENCE_EXAMPLES, "phi_er"),
    ("ambiguity_awareness_failure", awareness_module, AWARENESS_EXAMPLES, "ambiguity_awareness_failure"),
]


def build_user(metric: str, row: dict[str, Any], evidence: list[dict[str, str]]) -> str:
    reasoning = str(row.get("analysis_text") or "")
    if metric == "temporal_reasoning_failure":
        claim = str(row.get("claim") or "")
        ev_lines = "\n".join(f"- {e['text']}" for e in evidence) if evidence else "(no evidence provided)"
        return f"CLAIM:\n{claim}\n\nEVIDENCE:\n{ev_lines}\n\nREASONING:\n{reasoning}\n\nReturn only JSON."
    if metric == "evidence_reasoning_failure":
        ev_lines = "\n".join(f"- {e['text']}" for e in evidence) if evidence else "(no evidence provided)"
        return f"EVIDENCE:\n{ev_lines}\n\nREASONING:\n{reasoning}\n\nReturn only JSON."
    claim = str(row.get("claim") or "")
    return f"CLAIM:\n{claim}\n\nSYSTEM OUTPUT:\n{reasoning}\n\nReturn only JSON."


def run_metric(metric: str, module: Any, examples: str, field: str, rows: list[dict[str, Any]]) -> Path:
    out_path = _PROMPT_SENSITIVITY_DIR / "reasoning" / f"{metric}_fewshot.csv"
    variants = [v + examples for v in module.PROMPT_VARIANTS]
    n_variants = len(variants)
    result_fields = [field] if field != "ambiguity_awareness_failure" else ["alpha", "ambiguity_awareness_failure"]
    fieldnames = ["claim_id", "claim", "variant", *result_fields, "raw", "error"]
    total = len(rows) * n_variants
    done = 0
    with out_path.open("w", encoding="utf-8", newline="") as f_out:
        writer = csv.DictWriter(f_out, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            evidence = parse_evidence_json(str(row.get("evidence_json") or ""))
            user = build_user(metric, row, evidence)
            for variant_idx, system_prompt in enumerate(variants):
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
                        label=f"{metric}_fewshot",
                        attempts=3,
                        retry_sleep_s=2.0,
                    )
                    if field == "ambiguity_awareness_failure":
                        alpha = parse_binary_int_key(content, "alpha")
                        row_out = {"alpha": alpha, "ambiguity_awareness_failure": 1 - alpha}
                    else:
                        row_out = {field: parse_binary_int_key(content, field)}
                    writer.writerow(
                        {"claim_id": row["claim_id"], "claim": row["claim"], "variant": variant, **row_out, "raw": content, "error": ""}
                    )
                except Exception as e:  # noqa: BLE001
                    row_out = {f: "unknown" for f in result_fields}
                    writer.writerow(
                        {"claim_id": row["claim_id"], "claim": row["claim"], "variant": variant, **row_out, "raw": "", "error": f"{type(e).__name__}: {e}"}
                    )
                if done % 25 == 0 or done == total:
                    print(f"[{metric}] {done}/{total}", flush=True)
    print(f"Wrote: {out_path.resolve()}", flush=True)
    return out_path


def analyze(metric: str, out_path: Path, field: str, n_variants: int) -> dict[str, Any]:
    by_claim: dict[str, dict[int, int]] = {}
    n_errors = 0
    with out_path.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            if row.get("error") or row.get(field) in ("", "unknown"):
                n_errors += 1
                continue
            by_claim.setdefault(row["claim_id"], {})[int(row["variant"])] = int(float(row[field]))
    complete = [v for v in by_claim.values() if len(v) == n_variants]
    kappa_rows = [[v[i] for i in range(1, n_variants + 1)] for v in complete]
    unanimous = sum(1 for v in kappa_rows if len(set(v)) == 1)
    return {
        "metric": metric,
        "n_claims_complete": len(complete),
        "n_rows_with_errors": n_errors,
        "pct_unanimous": unanimous / len(complete) if complete else None,
        "fleiss_kappa": fleiss_kappa(kappa_rows),
    }


def main() -> None:
    if not can_reach_ollama("http://localhost:11434"):
        raise SystemExit("Ollama is not reachable.")
    with INPUT_CSV.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))

    summaries = {}
    t0 = time.time()
    for metric, module, examples, field in SPECS:
        out_path = run_metric(metric, module, examples, field, rows)
        summaries[metric] = analyze(metric, out_path, field, len(module.PROMPT_VARIANTS))
    elapsed = time.time() - t0

    summary_path = _PROMPT_SENSITIVITY_DIR / "reasoning" / "fewshot_reasoning_summary.json"
    summary_path.write_text(json.dumps(summaries, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summaries, indent=2))
    print(f"Done in {elapsed:.1f}s. Wrote: {summary_path.resolve()}", flush=True)


if __name__ == "__main__":
    main()
