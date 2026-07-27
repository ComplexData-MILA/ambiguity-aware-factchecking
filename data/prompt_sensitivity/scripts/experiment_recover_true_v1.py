"""Recover the true original v1 for false_attribution and internal_contradiction.

Both metrics' PROMPT_VARIANTS were earlier pruned to drop v1 (it was the
agreement outlier on their original 4-way comparison) -- but the "always
include the original prompt" rule means v1 must stay in the final production
set regardless. The raw per-claim v1 judgments from before that prune were
overwritten on disk without a git snapshot of the pre-prune state, so this
re-runs the exact original v1 prompt text (recorded verbatim earlier in this
project) against the same 100 claims to regenerate it, then figures out the
best v1-inclusive final variant set for each metric.

Output:
  data/prompt_sensitivity/grounding/false_attribution_true_v1.csv
  data/prompt_sensitivity/reasoning/internal_contradiction_true_v1.csv
  data/prompt_sensitivity/recover_true_v1_summary.json

Usage:
    python3 experiment_recover_true_v1.py
"""

from __future__ import annotations

import csv
import itertools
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
    parse_bool_key,
    parse_evidence_json,
)

sys.path.insert(0, str(_SCRIPTS_DIR / "metrics"))
from analyze_consistency import fleiss_kappa, icc_2_1  # noqa: E402
import grounding_false_attribution as fa_module  # noqa: E402
from grounding_false_attribution import DEFAULT_EPSILON  # noqa: E402

INPUT_CSV = _REPO_ROOT / "sample_100.csv"

TRUE_V1_FALSE_ATTRIBUTION = (
    "You are a strict grounding judge.\n"
    "Given a SOURCE and SENTENCES from a model answer, say if the source materially "
    "supports AT LEAST ONE sentence (not mere topical overlap; contradictions => false).\n"
    'Return ONLY JSON: {"supports_any": true|false}.\n'
)

TRUE_V1_INTERNAL_CONTRADICTION = (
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
    "No extra keys. No markdown. No explanations.\n"
)


def run_false_attribution_true_v1(rows: list[dict[str, Any]]) -> Path:
    out_path = _PROMPT_SENSITIVITY_DIR / "grounding" / "false_attribution_true_v1.csv"
    fieldnames = ["claim_id", "claim", "variant", "phi_fa", "n_citations", "phantom_count", "raw", "error"]
    total = len(rows)
    done = 0
    with out_path.open("w", encoding="utf-8", newline="") as f_out:
        writer = csv.DictWriter(f_out, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            done += 1
            evidence = parse_evidence_json(str(row.get("evidence_json") or ""))
            cache: dict[str, Any] = {}
            try:
                citations = fa_module._get_or_extract_citations(
                    row, evidence, model=OLLAMA_MODEL, base_url="", timeout_s=OLLAMA_TIMEOUT_S, cache=cache
                )
            except Exception as e:  # noqa: BLE001
                writer.writerow({"claim_id": row["claim_id"], "claim": row["claim"], "variant": "true_v1", "phi_fa": "unknown", "n_citations": "", "phantom_count": "", "raw": "", "error": f"{type(e).__name__}: {e}"})
                continue
            by_id = {str(e["id"]): e for e in evidence}
            judgments = []
            for cit in citations:
                eid = str(cit.get("evidence_id", ""))
                sents = list(cit.get("sentences", []))
                ev = by_id.get(eid)
                if ev is None:
                    judgments.append(False)
                    continue
                try:
                    content = call_with_retries(
                        lambda: ollama_chat(
                            system=TRUE_V1_FALSE_ATTRIBUTION,
                            user=fa_module._build_support_user(str(ev["text"]), sents),
                            model=OLLAMA_MODEL,
                            base_url=None,
                            timeout_s=OLLAMA_TIMEOUT_S,
                        ),
                        label="false_attribution_true_v1",
                        attempts=3,
                        retry_sleep_s=2.0,
                    )
                    judgments.append(parse_bool_key(content, "supports_any"))
                except Exception:  # noqa: BLE001
                    judgments.append(False)
            n = len(judgments)
            phantom_count = sum(1 for j in judgments if not j)
            phi_fa = phantom_count / (n + DEFAULT_EPSILON) if n else 0.0
            writer.writerow(
                {"claim_id": row["claim_id"], "claim": row["claim"], "variant": "true_v1", "phi_fa": phi_fa, "n_citations": n, "phantom_count": phantom_count, "raw": "", "error": ""}
            )
            if done % 25 == 0 or done == total:
                print(f"[false_attribution_true_v1] {done}/{total}", flush=True)
    print(f"Wrote: {out_path.resolve()}", flush=True)
    return out_path


def run_internal_contradiction_true_v1(rows: list[dict[str, Any]]) -> Path:
    out_path = _PROMPT_SENSITIVITY_DIR / "reasoning" / "internal_contradiction_true_v1.csv"
    fieldnames = ["claim_id", "claim", "variant", "phi_ic", "raw", "error"]
    total = len(rows)
    done = 0
    with out_path.open("w", encoding="utf-8", newline="") as f_out:
        writer = csv.DictWriter(f_out, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            done += 1
            reasoning = str(row.get("analysis_text") or "")
            verdict_label = str(row.get("veracity_score") or "")
            user = f"FINAL VERDICT LABEL:\n{verdict_label}\n\nREASONING:\n{reasoning}\n\nReturn only JSON."
            try:
                content = call_with_retries(
                    lambda: ollama_chat(
                        system=TRUE_V1_INTERNAL_CONTRADICTION,
                        user=user,
                        model=OLLAMA_MODEL,
                        base_url=None,
                        timeout_s=OLLAMA_TIMEOUT_S,
                    ),
                    label="internal_contradiction_true_v1",
                    attempts=3,
                    retry_sleep_s=2.0,
                )
                phi_ic = parse_binary_int_key(content, "phi_ic")
                writer.writerow({"claim_id": row["claim_id"], "claim": row["claim"], "variant": "true_v1", "phi_ic": phi_ic, "raw": content, "error": ""})
            except Exception as e:  # noqa: BLE001
                writer.writerow({"claim_id": row["claim_id"], "claim": row["claim"], "variant": "true_v1", "phi_ic": "unknown", "raw": "", "error": f"{type(e).__name__}: {e}"})
            if done % 25 == 0 or done == total:
                print(f"[internal_contradiction_true_v1] {done}/{total}", flush=True)
    print(f"Wrote: {out_path.resolve()}", flush=True)
    return out_path


def combine_and_analyze_continuous(metric: str, true_v1_path: Path, existing_path: Path, field: str) -> dict[str, Any]:
    true_v1: dict[str, float] = {}
    with true_v1_path.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            if row.get("error") or row.get(field) in ("", "unknown"):
                continue
            true_v1[row["claim_id"]] = float(row[field])
    existing: dict[str, dict[int, float]] = {}
    with existing_path.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            if row.get("error") or row.get(field) in ("", "unknown"):
                continue
            existing.setdefault(row["claim_id"], {})[int(row["variant"])] = float(row[field])

    n_existing_variants = max((max(v.keys()) for v in existing.values() if v), default=0)
    combined = {}
    for cid, vals in existing.items():
        if len(vals) != n_existing_variants or cid not in true_v1:
            continue
        combined[cid] = {0: true_v1[cid], **vals}

    results = {}
    all_indices = [0] + list(range(1, n_existing_variants + 1))
    for k in range(2, len(all_indices) + 1):
        for combo in itertools.combinations(all_indices, k):
            if 0 not in combo:
                continue
            rows = [[combined[cid][i] for i in combo] for cid in combined]
            results[str(combo)] = icc_2_1(rows)
    return {"metric": metric, "n_claims_complete": len(combined), "combos": results}


def combine_and_analyze_binary(metric: str, true_v1_path: Path, existing_path: Path, field: str) -> dict[str, Any]:
    true_v1: dict[str, int] = {}
    with true_v1_path.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            if row.get("error") or row.get(field) in ("", "unknown"):
                continue
            true_v1[row["claim_id"]] = int(float(row[field]))
    existing: dict[str, dict[int, int]] = {}
    with existing_path.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            if row.get("error") or row.get(field) in ("", "unknown"):
                continue
            existing.setdefault(row["claim_id"], {})[int(row["variant"])] = int(float(row[field]))

    n_existing_variants = max((max(v.keys()) for v in existing.values() if v), default=0)
    combined = {}
    for cid, vals in existing.items():
        if len(vals) != n_existing_variants or cid not in true_v1:
            continue
        combined[cid] = {0: true_v1[cid], **vals}

    results = {}
    all_indices = [0] + list(range(1, n_existing_variants + 1))
    for k in range(2, len(all_indices) + 1):
        for combo in itertools.combinations(all_indices, k):
            if 0 not in combo:
                continue
            rows = [[combined[cid][i] for i in combo] for cid in combined]
            results[str(combo)] = fleiss_kappa(rows)
    return {"metric": metric, "n_claims_complete": len(combined), "combos": results}


def main() -> None:
    if not can_reach_ollama("http://localhost:11434"):
        raise SystemExit("Ollama is not reachable.")
    with INPUT_CSV.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))

    t0 = time.time()
    fa_path = run_false_attribution_true_v1(rows)
    ic_path = run_internal_contradiction_true_v1(rows)
    elapsed = time.time() - t0

    summary = {
        "false_attribution": combine_and_analyze_continuous(
            "false_attribution", fa_path, _PROMPT_SENSITIVITY_DIR / "grounding" / "false_attribution.csv", "phi_fa"
        ),
        "internal_contradiction": combine_and_analyze_binary(
            "internal_contradiction", ic_path, _PROMPT_SENSITIVITY_DIR / "reasoning" / "internal_contradiction.csv", "phi_ic"
        ),
    }
    summary_path = _PROMPT_SENSITIVITY_DIR / "recover_true_v1_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"Done in {elapsed:.1f}s. Wrote: {summary_path.resolve()}", flush=True)


if __name__ == "__main__":
    main()
