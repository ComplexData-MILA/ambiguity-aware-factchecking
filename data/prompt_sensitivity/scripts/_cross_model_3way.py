"""3-way cross-model agreement (Meta llama3.1:8b, Google gemma2:9b, OpenAI
gpt-4o-mini via OpenRouter) on a subset of claims, for speed.

Monkeypatches ollama_common.ollama_chat so any model name containing "/"
(OpenRouter-style, e.g. "openai/gpt-4o-mini") is routed to OpenRouter
instead of the local Ollama HTTP endpoint. Metric modules under metrics/
call ollama_chat unchanged -- this lets the SAME run_variant() function and
PROMPT_VARIANTS work for all three models without editing any metric module.

Usage:
    python3 _cross_model_3way.py --metric evidence_reasoning_failure --n 30
    python3 _cross_model_3way.py --metric evidence_reasoning_failure --metric temporal_reasoning_failure --metric false_attribution --metric geographic_underspecification --n 30
"""

from __future__ import annotations

import argparse
import csv
import importlib
import sys
from pathlib import Path
from typing import Any

_SCRIPTS_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _SCRIPTS_DIR.parents[2]
for _p in (str(_SCRIPTS_DIR), str(_REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import ollama_common as oc  # noqa: E402
from openrouter_common import openrouter_chat  # noqa: E402
import analyze_consistency as ac  # noqa: E402
import src.output_layer.grounding.false_attribution as _fa_module  # noqa: E402

_REAL_OLLAMA_CHAT = oc.ollama_chat
_REAL_FA_OLLAMA_CHAT = _fa_module._ollama_chat


def _dispatch_chat(*, system, user, model, base_url=None, timeout_s=120.0, temperature=0.0, response_format=None):
    if "/" in model:
        return openrouter_chat(system=system, user=user, model=model, timeout_s=timeout_s, temperature=temperature)
    return _REAL_OLLAMA_CHAT(
        system=system, user=user, model=model, base_url=base_url, timeout_s=timeout_s,
        temperature=temperature, response_format=response_format,
    )


def _dispatch_fa_chat(*, model, base_url, system, user, timeout_s, temperature=0.0, response_format=None):
    if "/" in model:
        return openrouter_chat(system=system, user=user, model=model, timeout_s=timeout_s, temperature=temperature)
    return _REAL_FA_OLLAMA_CHAT(
        model=model, base_url=base_url, system=system, user=user, timeout_s=timeout_s,
        temperature=temperature, response_format=response_format,
    )


# false_attribution's citation-extraction step calls this module's OWN private
# _ollama_chat directly (bypassing ollama_common entirely) -- must patch both
# call sites or extraction stays pinned to Ollama even when judging via
# OpenRouter, silently re-mixing models within one "column".
oc.ollama_chat = _dispatch_chat
_fa_module._ollama_chat = _dispatch_fa_chat

MODELS = ["llama3.1:8b", "gemma2:9b", "openai/gpt-4o-mini"]
MODEL_LABELS = {"llama3.1:8b": "llama", "gemma2:9b": "gemma", "openai/gpt-4o-mini": "gpt4o_mini"}

_INPUT_CSV = _REPO_ROOT / "sample_100.csv"

METRIC_MODULES = {
    "evidence_reasoning_failure": "metrics.reasoning_evidence_integration",
    "temporal_reasoning_failure": "metrics.reasoning_temporal",
    "geographic_underspecification": "metrics.claim_geographic_underspecification",
    "lexical_polysemy": "metrics.claim_lexical_polysemy",
    "temporal_underspecification": "metrics.claim_temporal_underspecification",
    "false_attribution": "metrics.grounding_false_attribution",
}


def load_evidence(evidence_json: str) -> list[dict[str, str]]:
    return oc.parse_evidence_json(evidence_json)


def run_metric(metric: str, n: int) -> dict[str, Any]:
    module = importlib.import_module(METRIC_MODULES[metric])
    with _INPUT_CSV.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))[:n]

    field = {
        "evidence_reasoning_failure": "phi_er",
        "temporal_reasoning_failure": "phi_tr",
        "geographic_underspecification": "geographic_underspecification",
        "lexical_polysemy": "claim_level_score_approx",
        "temporal_underspecification": "temporal_underspecification",
        "false_attribution": "phi_fa",
    }[metric]
    kind = "binary" if field in ("phi_er", "phi_tr") else "continuous"

    per_claim: list[dict[str, Any]] = []
    for i, row in enumerate(rows):
        evidence = load_evidence(row.get("evidence_json", ""))
        entry: dict[str, Any] = {"claim_id": row.get("claim_id", ""), "claim": row.get("claim", "")}
        for model in MODELS:
            try:
                result = module.run_variant(row, evidence, 0, model=model, timeout_s=90.0)
                entry[MODEL_LABELS[model]] = result.get(field)
                entry[f"{MODEL_LABELS[model]}_error"] = result.get("error", "")
            except Exception as e:  # noqa: BLE001
                entry[MODEL_LABELS[model]] = None
                entry[f"{MODEL_LABELS[model]}_error"] = f"{type(e).__name__}: {e}"
        per_claim.append(entry)
        print(f"[{metric}] {i + 1}/{len(rows)} done", flush=True)

    rows_for_stat: list[list[float]] = []
    for entry in per_claim:
        vals = []
        ok = True
        for model in MODELS:
            v = entry[MODEL_LABELS[model]]
            if v is None or v == "unknown" or entry.get(f"{MODEL_LABELS[model]}_error"):
                ok = False
                break
            vals.append(float(v))
        if ok:
            rows_for_stat.append(vals)

    pairwise = {}
    labels = [MODEL_LABELS[m] for m in MODELS]
    for i in range(3):
        for j in range(i + 1, 3):
            pair_rows = [[r[i], r[j]] for r in rows_for_stat]
            if kind == "binary":
                pair_rows_int = [[int(round(x)) for x in r] for r in pair_rows]
                stat = ac.fleiss_kappa(pair_rows_int)
            else:
                stat = ac.icc_2_1(pair_rows)
            pairwise[f"{labels[i]}_vs_{labels[j]}"] = stat

    if kind == "binary":
        all_rows_int = [[int(round(x)) for x in r] for r in rows_for_stat]
        overall = ac.fleiss_kappa(all_rows_int)
    else:
        overall = ac.icc_2_1(rows_for_stat)

    return {
        "metric": metric,
        "kind": kind,
        "n": len(rows_for_stat),
        "n_total": len(per_claim),
        "pairwise": pairwise,
        "overall_3way": overall,
        "per_claim": per_claim,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--metric", action="append", required=True)
    parser.add_argument("--n", type=int, default=30)
    args = parser.parse_args()

    out_dir = Path(__file__).resolve().parents[1] / "cross_model_3way"
    out_dir.mkdir(parents=True, exist_ok=True)

    for metric in args.metric:
        result = run_metric(metric, args.n)
        print(f"=== {metric} (n={result['n']}/{result['n_total']}) ===")
        print(f"  overall 3-way: {result['overall_3way']}")
        for pair, stat in result["pairwise"].items():
            print(f"  {pair}: {stat}")

        out_csv = out_dir / f"{metric}.csv"
        fieldnames = ["claim_id", "claim"] + [MODEL_LABELS[m] for m in MODELS] + [f"{MODEL_LABELS[m]}_error" for m in MODELS]
        with out_csv.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for entry in result["per_claim"]:
                writer.writerow({k: entry.get(k, "") for k in fieldnames})
        print(f"Wrote: {out_csv}")


if __name__ == "__main__":
    main()
