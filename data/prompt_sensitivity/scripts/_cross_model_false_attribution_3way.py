"""3-way (llama3.1:8b / gemma2:9b / openai:gpt-4o-mini via OpenRouter) version
of the false_attribution confound fix: citation extraction is run ONCE with
llama (shared set for all three judges), then each of the three models judges
the SAME (source, sentences) pairs -- isolating judge-model disagreement from
extraction-model disagreement, same rationale as
_cross_model_false_attribution_fixed.py but extended to a 3rd provider.

Run on a subset (default 30 claims) for speed, per user instruction.
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path
from typing import Any

_SCRIPTS_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _SCRIPTS_DIR.parents[1].parent
for _p in (str(_SCRIPTS_DIR), str(_REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from ollama_common import call_with_retries, ollama_chat, parse_bool_key  # noqa: E402
from openrouter_common import openrouter_chat  # noqa: E402
from src.output_layer.grounding.false_attribution import (  # noqa: E402
    DEFAULT_EPSILON,
    extract_citations_with_ollama,
)
from metrics.grounding_false_attribution import PROMPT_VARIANTS, _build_support_user  # noqa: E402
import analyze_consistency as ac  # noqa: E402

INPUT_CSV = _REPO_ROOT / "sample_100.csv"
OUT_CSV = _SCRIPTS_DIR.parent / "grounding" / "false_attribution_crossmodel_3way.csv"

SYSTEM_PROMPT = PROMPT_VARIANTS[0]  # v1, held constant

MODELS = ["llama3.1:8b", "gemma2:9b", "openai/gpt-4o-mini"]
MODEL_LABELS = {"llama3.1:8b": "llama", "gemma2:9b": "gemma", "openai/gpt-4o-mini": "gpt4o_mini"}


def load_evidence(evidence_json: str) -> list[dict[str, str]]:
    import json

    try:
        parsed = json.loads(evidence_json) if evidence_json else []
    except Exception:
        parsed = []
    out = []
    for item in parsed if isinstance(parsed, list) else []:
        if isinstance(item, dict):
            out.append({"id": str(item.get("id", "")), "text": str(item.get("text", ""))})
    return out


def judge_with_model(model: str, source_text: str, sentences: list[str]) -> bool:
    if "/" in model:
        content = call_with_retries(
            lambda: openrouter_chat(
                system=SYSTEM_PROMPT,
                user=_build_support_user(source_text, sentences),
                model=model,
                timeout_s=90.0,
            ),
            label="false_attribution_crossmodel_3way",
            attempts=3,
            retry_sleep_s=2.0,
        )
    else:
        content = call_with_retries(
            lambda: ollama_chat(
                system=SYSTEM_PROMPT,
                user=_build_support_user(source_text, sentences),
                model=model,
                base_url=None,
                timeout_s=90.0,
            ),
            label="false_attribution_crossmodel_3way",
            attempts=3,
            retry_sleep_s=2.0,
        )
    return parse_bool_key(content, "supports_any")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=30)
    args = parser.parse_args()

    with INPUT_CSV.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))[: args.n]

    # Phase 1: extract citations for every claim with llama (shared set for all judges).
    per_claim: list[dict[str, Any]] = []
    for i, row in enumerate(rows):
        claim_id = row.get("claim_id", "")
        claim = row.get("claim", "")
        evidence = load_evidence(row.get("evidence_json", ""))
        analysis = str(row.get("analysis_text") or "")
        entry: dict[str, Any] = {"claim_id": claim_id, "claim": claim, "error": ""}
        try:
            citations, _raw, _ok = extract_citations_with_ollama(
                evidence=evidence,
                model_output=analysis,
                ollama_base_url=None,
                ollama_model="llama3.1:8b",
                timeout_s=90.0,
            )
            by_id = {str(e["id"]): e for e in evidence}
            pairs = []
            for cit in citations:
                eid = str(cit.get("evidence_id", ""))
                sents = list(cit.get("sentences", []))
                ev = by_id.get(eid)
                pairs.append((ev["text"] if ev else None, sents))
            entry["pairs"] = pairs
            entry["n_citations"] = len(citations)
        except Exception as e:  # noqa: BLE001
            entry["pairs"] = []
            entry["n_citations"] = 0
            entry["error"] = f"{type(e).__name__}: {e}"
        per_claim.append(entry)
        if (i + 1) % 10 == 0:
            print(f"[extract {i + 1}/{len(rows)}] done", flush=True)

    # Phase 2-4: judge every (claim, citation) pair with each model in turn
    # (one model loaded/reached throughout its phase -- never interleaved).
    for model in MODELS:
        label = MODEL_LABELS[model]
        for entry in per_claim:
            entry[f"{label}_judgments"] = [
                False if text is None else judge_with_model(model, text, sents)
                for text, sents in entry["pairs"]
            ]
        print(f"{label} judging done", flush=True)

    fieldnames = ["claim_id", "claim", "n_citations", "phi_fa_llama", "phi_fa_gemma", "phi_fa_gpt4o_mini", "error"]
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    rows_for_stat: list[list[float]] = []
    with OUT_CSV.open("w", encoding="utf-8", newline="") as f_out:
        writer = csv.DictWriter(f_out, fieldnames=fieldnames)
        writer.writeheader()
        for entry in per_claim:
            n_cit = entry["n_citations"]
            if entry["error"]:
                writer.writerow(
                    {
                        "claim_id": entry["claim_id"],
                        "claim": entry["claim"],
                        "n_citations": "",
                        "phi_fa_llama": "",
                        "phi_fa_gemma": "",
                        "phi_fa_gpt4o_mini": "",
                        "error": entry["error"],
                    }
                )
                continue
            phis = {}
            for model in MODELS:
                label = MODEL_LABELS[model]
                judgments = entry[f"{label}_judgments"]
                phis[label] = (
                    sum(1 for j in judgments if not j) / (n_cit + DEFAULT_EPSILON) if n_cit else 0.0
                )
            writer.writerow(
                {
                    "claim_id": entry["claim_id"],
                    "claim": entry["claim"],
                    "n_citations": n_cit,
                    "phi_fa_llama": phis["llama"],
                    "phi_fa_gemma": phis["gemma"],
                    "phi_fa_gpt4o_mini": phis["gpt4o_mini"],
                    "error": "",
                }
            )
            rows_for_stat.append([phis["llama"], phis["gemma"], phis["gpt4o_mini"]])
    print(f"Wrote: {OUT_CSV}")

    labels = [MODEL_LABELS[m] for m in MODELS]
    pairwise = {}
    for i in range(3):
        for j in range(i + 1, 3):
            pair_rows = [[r[i], r[j]] for r in rows_for_stat]
            pairwise[f"{labels[i]}_vs_{labels[j]}"] = ac.icc_2_1(pair_rows)
    overall = ac.icc_2_1(rows_for_stat)
    print(f"=== false_attribution (confound-fixed, n={len(rows_for_stat)}/{len(per_claim)}) ===")
    print(f"  overall 3-way: {overall}")
    for pair, stat in pairwise.items():
        print(f"  {pair}: {stat}")


if __name__ == "__main__":
    main()
