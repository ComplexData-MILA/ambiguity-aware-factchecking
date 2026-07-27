"""Generalization of experiment_alt_model.py: rerun EVERY metric's current
kept PROMPT_VARIANTS (unchanged -- includes the true original v1 for every
metric, since that's just what's already in each metrics/*.py file) against
the same 100 claims with qwen2.5:7b-instruct instead of llama3.1:8b, to see
whether qwen's big reliability jump on geographic_underspecification
(ICC 0.569 -> 0.901) generalizes across metrics.

Output:
  data/prompt_sensitivity/<type>/<metric>_qwen.csv
  data/prompt_sensitivity/alt_model_all_summary.json

Usage:
    python3 experiment_alt_model_all.py [--metric NAME ...]
"""

from __future__ import annotations

import argparse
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

from ollama_common import can_reach_ollama, parse_evidence_json  # noqa: E402
from analyze_consistency import fleiss_kappa, icc_2_1  # noqa: E402

from metrics import (  # noqa: E402
    claim_geographic_underspecification,
    claim_lexical_polysemy,
    claim_temporal_underspecification,
    grounding_false_attribution,
    grounding_instruction_ambiguity,
    reasoning_ambiguity_awareness,
    reasoning_evidence_integration,
    reasoning_internal_contradiction,
    reasoning_temporal,
)

METRIC_MODULES = {
    m.METRIC_NAME: m
    for m in (
        grounding_false_attribution,
        grounding_instruction_ambiguity,
        reasoning_ambiguity_awareness,
        reasoning_evidence_integration,
        reasoning_internal_contradiction,
        reasoning_temporal,
        claim_lexical_polysemy,
        claim_geographic_underspecification,
        claim_temporal_underspecification,
    )
}

# metric_name -> (primary_field, kind)
FIELD_KIND = {
    "false_attribution": ("phi_fa", "continuous"),
    "instruction_ambiguity": ("phi_ti", "binary"),
    "ambiguity_awareness_failure": ("ambiguity_awareness_failure", "binary"),
    "evidence_reasoning_failure": ("phi_er", "binary"),
    "internal_contradiction": ("phi_ic", "binary"),
    "temporal_reasoning_failure": ("phi_tr", "binary"),
    "lexical_polysemy": ("claim_level_score_approx", "continuous"),
    "geographic_underspecification": ("geographic_underspecification", "continuous"),
    "temporal_underspecification": ("temporal_underspecification", "continuous"),
}

INPUT_CSV = _REPO_ROOT / "sample_100.csv"
ALT_MODEL = "qwen2.5:7b-instruct"


def _pearson_corr(xs: list[float], ys: list[float]) -> float | None:
    import statistics as st
    if len(xs) < 2 or len(xs) != len(ys):
        return None
    mx, my = st.mean(xs), st.mean(ys)
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    dx = sum((x - mx) ** 2 for x in xs) ** 0.5
    dy = sum((y - my) ** 2 for y in ys) ** 0.5
    if dx == 0 or dy == 0:
        return None
    return num / (dx * dy)


def run_metric(module: Any, rows: list[dict[str, Any]]) -> Path:
    out_path = _PROMPT_SENSITIVITY_DIR / module.AMBIGUITY_TYPE / f"{module.METRIC_NAME}_qwen.csv"
    fieldnames = ["claim_id", "claim", "variant", *module.RESULT_FIELDS, "raw", "error"]
    n_variants = len(module.PROMPT_VARIANTS)
    total = len(rows) * n_variants
    done = 0
    with out_path.open("w", encoding="utf-8", newline="") as f_out:
        writer = csv.DictWriter(f_out, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            evidence = parse_evidence_json(str(row.get("evidence_json") or ""))
            cache: dict[str, Any] = {}
            for variant_idx in range(n_variants):
                variant = str(variant_idx + 1)
                done += 1
                result = module.run_variant(row, evidence, variant_idx, model=ALT_MODEL, cache=cache)
                writer.writerow({"claim_id": row["claim_id"], "claim": row["claim"], "variant": variant, **result})
                if done % 25 == 0 or done == total:
                    print(f"[{module.METRIC_NAME}] {done}/{total}", flush=True)
    print(f"Wrote: {out_path.resolve()}", flush=True)
    return out_path


def analyze(metric: str, out_path: Path, field: str, kind: str, n_variants: int) -> dict[str, Any]:
    by_claim: dict[str, dict[int, Any]] = {}
    n_errors = 0
    with out_path.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            raw = row.get(field, "")
            if row.get("error") or raw in ("", "unknown"):
                n_errors += 1
                continue
            v = int(row["variant"])
            val = int(float(raw)) if kind == "binary" else float(raw)
            by_claim.setdefault(row["claim_id"], {})[v] = val

    complete = [vals for vals in by_claim.values() if len(vals) == n_variants]
    rows_ordered = [[vals[i] for i in range(1, n_variants + 1)] for vals in complete]

    result: dict[str, Any] = {
        "metric": metric,
        "kind": kind,
        "n_claims_complete": len(complete),
        "n_rows_with_errors": n_errors,
    }
    if kind == "binary":
        unanimous = sum(1 for r in rows_ordered if len(set(r)) == 1)
        result["pct_unanimous"] = unanimous / len(rows_ordered) if rows_ordered else None
        result["fleiss_kappa"] = fleiss_kappa(rows_ordered)
    else:
        series = {i: [vals[i] for vals in complete] for i in range(1, n_variants + 1)}
        result["correlations_vs_variant_1"] = {
            f"variant_1_vs_variant_{i}": _pearson_corr(series[1], series[i]) for i in range(2, n_variants + 1)
        }
        result["icc_2_1"] = icc_2_1(rows_ordered)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--metric", action="append", choices=[*METRIC_MODULES.keys(), "all"])
    args = parser.parse_args()
    metrics = args.metric or ["all"]
    selected = list(METRIC_MODULES.keys()) if "all" in metrics else list(dict.fromkeys(metrics))

    if not can_reach_ollama("http://localhost:11434"):
        raise SystemExit("Ollama is not reachable.")
    with INPUT_CSV.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))

    summaries = {}
    t0 = time.time()
    for name in selected:
        module = METRIC_MODULES[name]
        out_path = run_metric(module, rows)
        field, kind = FIELD_KIND[name]
        summaries[name] = analyze(name, out_path, field, kind, len(module.PROMPT_VARIANTS))
        print(json.dumps(summaries[name], indent=None), flush=True)
    elapsed = time.time() - t0

    summary_path = _PROMPT_SENSITIVITY_DIR / "alt_model_all_summary.json"
    summary_path.write_text(json.dumps(summaries, indent=2) + "\n", encoding="utf-8")
    print(f"Done: {len(selected)} metric(s) in {elapsed:.1f}s. Wrote: {summary_path.resolve()}", flush=True)


if __name__ == "__main__":
    main()
