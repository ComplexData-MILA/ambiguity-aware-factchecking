"""Test whether geographic_underspecification's low reliability (ICC~0.57) is
specific to llama3.1:8b, or a general small-model limitation, by rerunning
the exact same 3 kept PROMPT_VARIANTS (unchanged, original heuristic) against
the same 100 claims with qwen2.5:7b-instruct instead.

This directly tests the hypothesis (after 3 rejected prompt/data-level fixes:
paragraph-only restructuring, criterion tightening, heuristic-bug fix -- none
moved ICC meaningfully) that the residual disagreement is a model-capability
ceiling, not something fixable by wording.

Output:
  data/prompt_sensitivity/claim/geographic_underspecification_qwen.csv
  data/prompt_sensitivity/claim/alt_model_summary.json

Usage:
    python3 experiment_alt_model.py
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

from ollama_common import can_reach_ollama  # noqa: E402

sys.path.insert(0, str(_SCRIPTS_DIR / "metrics"))
from analyze_consistency import icc_2_1, _pearson_corr  # noqa: E402
import claim_geographic_underspecification as geo_module  # noqa: E402

INPUT_CSV = _REPO_ROOT / "sample_100.csv"
ALT_MODEL = "qwen2.5:7b-instruct"


def parse_evidence_json(raw: str) -> list[dict[str, str]]:
    s = (raw or "").strip()
    if not s:
        return []
    try:
        obj = json.loads(s)
    except json.JSONDecodeError:
        return []
    if not isinstance(obj, list):
        return []
    return [{"id": str(i.get("id", "")), "text": str(i.get("text", ""))} for i in obj if isinstance(i, dict)]


def run(rows: list[dict[str, Any]]) -> Path:
    out_path = _PROMPT_SENSITIVITY_DIR / "claim" / "geographic_underspecification_qwen.csv"
    fieldnames = ["claim_id", "claim", "variant", "geographic_underspecification", "raw", "error"]
    n_variants = len(geo_module.PROMPT_VARIANTS)
    total = len(rows) * n_variants
    done = 0
    with out_path.open("w", encoding="utf-8", newline="") as f_out:
        writer = csv.DictWriter(f_out, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            evidence = parse_evidence_json(str(row.get("evidence_json") or ""))
            for variant_idx in range(n_variants):
                variant = str(variant_idx + 1)
                done += 1
                result = geo_module.run_variant(row, evidence, variant_idx, model=ALT_MODEL)
                writer.writerow(
                    {
                        "claim_id": row["claim_id"],
                        "claim": row["claim"],
                        "variant": variant,
                        "geographic_underspecification": result.get("geographic_underspecification"),
                        "raw": result.get("raw", ""),
                        "error": result.get("error", ""),
                    }
                )
                if done % 25 == 0 or done == total:
                    print(f"[alt_model] {done}/{total}", flush=True)
    print(f"Wrote: {out_path.resolve()}", flush=True)
    return out_path


def analyze(out_path: Path, n_variants: int) -> dict[str, Any]:
    by_claim: dict[str, dict[int, float]] = {}
    n_errors = 0
    with out_path.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            if row.get("error") or row.get("geographic_underspecification") in ("", "unknown"):
                n_errors += 1
                continue
            by_claim.setdefault(row["claim_id"], {})[int(row["variant"])] = float(row["geographic_underspecification"])
    complete = [v for v in by_claim.values() if len(v) == n_variants]
    icc_rows = [[v[i] for i in range(1, n_variants + 1)] for v in complete]
    series = {i: [v[i] for v in complete] for i in range(1, n_variants + 1)}
    return {
        "model": ALT_MODEL,
        "n_claims_complete": len(complete),
        "n_rows_with_errors": n_errors,
        "correlations_vs_variant_1": {
            f"variant_1_vs_variant_{i}": _pearson_corr(series[1], series[i]) for i in range(2, n_variants + 1)
        },
        "icc_2_1": icc_2_1(icc_rows),
    }


def main() -> None:
    if not can_reach_ollama("http://localhost:11434"):
        raise SystemExit("Ollama is not reachable.")
    with INPUT_CSV.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    t0 = time.time()
    out_path = run(rows)
    elapsed = time.time() - t0
    summary = analyze(out_path, len(geo_module.PROMPT_VARIANTS))
    summary_path = _PROMPT_SENSITIVITY_DIR / "claim" / "alt_model_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"Done in {elapsed:.1f}s. Wrote: {summary_path.resolve()}", flush=True)


if __name__ == "__main__":
    main()
