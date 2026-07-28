"""Fixes the false_attribution cross-model confound: citation extraction was
previously run with model=model, so llama's run extracted citations with
llama and gemma's run extracted with gemma -- the two runs weren't even
judging the same citation sets (n_citations differed on 68/100 claims).

This re-runs the SUPPORT-JUDGE step only (v1 prompt) for BOTH models over the
SAME llama-extracted citation set, isolating judge-model disagreement from
extraction-model disagreement.
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

_SCRIPTS_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _SCRIPTS_DIR.parents[1].parent
for _p in (str(_SCRIPTS_DIR), str(_REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from ollama_common import call_with_retries, ollama_chat, parse_bool_key  # noqa: E402
from src.output_layer.grounding.false_attribution import (  # noqa: E402
    DEFAULT_EPSILON,
    extract_citations_with_ollama,
)
from metrics.grounding_false_attribution import PROMPT_VARIANTS, _build_support_user  # noqa: E402

INPUT_CSV = _REPO_ROOT / "sample_100.csv"
OUT_CSV = _SCRIPTS_DIR.parent / "grounding" / "false_attribution_crossmodel_fixed.csv"

SYSTEM_PROMPT = PROMPT_VARIANTS[0]  # v1, held constant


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
    content = call_with_retries(
        lambda: ollama_chat(
            system=SYSTEM_PROMPT,
            user=_build_support_user(source_text, sentences),
            model=model,
            base_url=None,
            timeout_s=90.0,
        ),
        label="false_attribution_crossmodel",
        attempts=3,
        retry_sleep_s=2.0,
    )
    return parse_bool_key(content, "supports_any")


def main() -> None:
    with INPUT_CSV.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))[:100]

    # Phase 1: extract citations for every claim with llama (shared set for both sides).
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
            print(f"[extract {i + 1}/{len(rows)}] done")

    # Phase 2: judge every (claim, citation) pair with llama (one model loaded throughout).
    for entry in per_claim:
        entry["llama_judgments"] = [
            False if text is None else judge_with_model("llama3.1:8b", text, sents)
            for text, sents in entry["pairs"]
        ]
    print("llama judging done")

    # Phase 3: judge every (claim, citation) pair with gemma (model swapped once).
    for entry in per_claim:
        entry["gemma_judgments"] = [
            False if text is None else judge_with_model("gemma2:9b", text, sents)
            for text, sents in entry["pairs"]
        ]
    print("gemma judging done")

    fieldnames = ["claim_id", "claim", "n_citations", "phi_fa_llama", "phi_fa_gemma", "error"]
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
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
                        "error": entry["error"],
                    }
                )
                continue
            phi_llama = (
                sum(1 for j in entry["llama_judgments"] if not j) / (n_cit + DEFAULT_EPSILON) if n_cit else 0.0
            )
            phi_gemma = (
                sum(1 for j in entry["gemma_judgments"] if not j) / (n_cit + DEFAULT_EPSILON) if n_cit else 0.0
            )
            writer.writerow(
                {
                    "claim_id": entry["claim_id"],
                    "claim": entry["claim"],
                    "n_citations": n_cit,
                    "phi_fa_llama": phi_llama,
                    "phi_fa_gemma": phi_gemma,
                    "error": "",
                }
            )
    print(f"Wrote: {OUT_CSV}")


if __name__ == "__main__":
    main()
