"""Targeted fix experiment for temporal_reasoning_failure and
evidence_reasoning_failure: tighten ONE specific failure criterion that
disagreement diagnosis showed is over-firing, holding everything else
(framing, other criteria, JSON schema) fixed on the 3 currently-kept
variants.

Diagnosis (see RESULTS.md):
  temporal_reasoning_failure: 12/12 v1-vs-(v2==v3) disagreements were v1=0,
  v2=v3=1, and in every sampled case the reasoning had NO temporal content at
  all -- the "draws a causal/temporal conclusion not supported by evidence"
  bullet was firing on any hedged/qualified conclusion, temporal or not.

  evidence_reasoning_failure: 10/10 v1-vs-(v2==v3) disagreements were v1=1,
  v2=v3=0, and sampled cases showed v1 flagging "cherry-picking" on reasoning
  that explicitly acknowledged mixed evidence and reached a qualified/
  majority-based conclusion -- arguably correct integration, not a failure.

Fix: reword only the offending bullet in ALL 3 kept variants (same tightened
wording appended in each variant's own style) to explicitly exclude the
over-firing case, then rerun against the same 100 claims and compare kappa.

Every run in this project must include the TRUE, byte-for-byte unmodified v1
(the verbatim original pipeline prompt -- the one that generated all the
cross-dataset ambiguity results) as an untouched control alongside whatever
is being tested, so every experiment stays comparable to that reference
rather than only to other experimental variants. Variant 1 below is that true
original; variants 2-4 are the 3 tightened rewrites (including a tightened
copy of v1's own wording, kept separate from true v1).

Output:
  data/prompt_sensitivity/reasoning/{metric}_tightened.csv
  data/prompt_sensitivity/reasoning/tightened_summary.json

Usage:
    python3 experiment_criterion_tightening.py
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

TEMPORAL_VARIANTS: list[str] = [
    # v1: TRUE unmodified original (untouched control -- the prompt that
    # generated the cross-dataset results). Not tightened.
    (
        "You are a strict temporal reasoning judge for fact-checking.\n"
        "Given a CLAIM, EVIDENCE, and MODEL REASONING, decide if the reasoning fails temporally.\n"
        "Mark phi_tr=1 if the reasoning:\n"
        "- Ignores or misinterprets time scope in the claim (e.g., 'in 2019', 'as of', 'before/after').\n"
        "- Gets event order wrong, confuses dates, or mixes time periods.\n"
        "- Draws causal/temporal conclusions not supported by evidence.\n"
        "Otherwise phi_tr=0.\n"
        "Return ONLY JSON with exactly one key: phi_tr.\n"
        "phi_tr must be 0 or 1.\n"
        "Examples:\n"
        '{"phi_tr": 0}\n'
        '{"phi_tr": 1}\n'
        "No extra keys. No markdown. No explanations.\n"
    ),
    # v2 (tightened copy of v1's own wording, bullet 3 only -- NOT the true
    # original; kept separate so we can see what tightening changed vs v1 itself).
    (
        "You are a strict temporal reasoning judge for fact-checking.\n"
        "Given a CLAIM, EVIDENCE, and MODEL REASONING, decide if the reasoning fails temporally.\n"
        "Mark phi_tr=1 if the reasoning:\n"
        "- Ignores or misinterprets time scope in the claim (e.g., 'in 2019', 'as of', 'before/after').\n"
        "- Gets event order wrong, confuses dates, or mixes time periods.\n"
        "- Draws a conclusion that depends on a specific temporal relationship (one event causing or "
        "preceding another, or a trend continuing/changing over a period) that the evidence does not "
        "establish. Do NOT flag this if the claim and reasoning have no temporal or sequential content "
        "at all -- a merely hedged or partially-supported conclusion is not, by itself, a temporal failure.\n"
        "Otherwise phi_tr=0.\n"
        "Return ONLY JSON with exactly one key: phi_tr.\n"
        "phi_tr must be 0 or 1.\n"
        "Examples:\n"
        '{"phi_tr": 0}\n'
        '{"phi_tr": 1}\n'
        "No extra keys. No markdown. No explanations.\n"
    ),
    # v3 (checklist style), tightened.
    (
        "Task: temporal-reasoning audit.\n"
        "Given: CLAIM, EVIDENCE, REASONING.\n"
        "Failure checklist (phi_tr = 1 if ANY apply):\n"
        "- Ignores or misreads the claim's time scope (e.g. 'in 2019', 'as of', 'before/after')\n"
        "- Gets event order wrong or confuses dates/time periods\n"
        "- Draws a conclusion that depends on a specific temporal relationship (causation over time, "
        "sequence, or a trend/duration) that the evidence does not establish. Do NOT flag this if there "
        "is no temporal or sequential content in the claim/reasoning at all -- a merely hedged or "
        "partially-supported conclusion is not, by itself, a temporal failure.\n"
        "If none apply, phi_tr = 0.\n"
        'Output JSON only: {"phi_tr": 0} or {"phi_tr": 1}. No extra keys, no markdown, no '
        "explanation.\n"
    ),
    # v3 (question-first style), tightened.
    (
        "Question: does the REASONING below contain a temporal reasoning failure, given the CLAIM "
        "and EVIDENCE?\n"
        "Answer phi_tr=1 if it misreads the claim's time scope, mishandles event order/dates, or "
        "draws a conclusion that depends on a specific temporal relationship (causation over time, "
        "sequence, or a trend/duration) that the evidence does not establish. Do NOT answer 1 for this "
        "last case if there is no temporal or sequential content in the claim/reasoning at all -- a "
        "merely hedged or partially-supported conclusion is not, by itself, a temporal failure.\n"
        "Answer phi_tr=0 if the temporal reasoning is sound (or not applicable).\n"
        'Reply with only: {"phi_tr": 1} or {"phi_tr": 0}.\n'
    ),
]

EVIDENCE_VARIANTS: list[str] = [
    # v1: verbatim original, tightened bullet 2 only.
    (
        "You are a strict evidence-integration judge for fact-checking reasoning.\n"
        "Given EVIDENCE (multiple items) and MODEL REASONING, decide whether the reasoning correctly integrates the relevant evidence.\n"
        "Mark phi_er=1 if the reasoning:\n"
        "- Ignores key relevant evidence items.\n"
        "- Cherry-picks one item while conspicuously ignoring or contradicting others that point a "
        "different direction, WITHOUT acknowledging the conflict. Do NOT flag this if the reasoning "
        "explicitly acknowledges mixed/conflicting evidence and reaches a qualified or majority-based "
        "conclusion -- that is correct integration, not a failure.\n"
        "- Misattributes content across evidence items.\n"
        "- Draws conclusions that require combining items but does not do so correctly.\n"
        "Otherwise phi_er=0.\n"
        "Return ONLY JSON with exactly one key: phi_er.\n"
        "phi_er must be 0 or 1.\n"
        "Examples:\n"
        '{"phi_er": 0}\n'
        '{"phi_er": 1}\n'
        "No extra keys. No markdown. No explanations.\n"
    ),
    # v2 (paragraph style), tightened.
    (
        "You are judging whether a piece of fact-checking REASONING correctly integrates multiple "
        "EVIDENCE items. Set phi_er to 1 if the reasoning ignores evidence items that matter, "
        "cherry-picks one item while conspicuously ignoring or contradicting others that point a "
        "different direction without acknowledging the conflict (note: explicitly acknowledging mixed "
        "or conflicting evidence and reaching a qualified or majority-based conclusion is correct "
        "integration, not a failure, and should NOT be flagged), misattributes information from one "
        "evidence item to another, or reaches a conclusion that required combining evidence but does "
        "not actually combine it correctly. Set phi_er to 0 if none of those failures occur. Return "
        "JSON only, with a single key phi_er set to 0 or 1 — no other keys, no markdown, no "
        "explanation.\n"
    ),
    # v3 (was v4, question-first style), tightened.
    (
        "Question: does the REASONING below fail to properly integrate the EVIDENCE items provided?\n"
        "Answer phi_er=1 if it ignores relevant evidence, cherry-picks one item while conspicuously "
        "ignoring or contradicting others that point a different direction without acknowledging the "
        "conflict, misattributes content across items, or mis-combines evidence needed for its "
        "conclusion. Do NOT answer 1 just because the reasoning explicitly acknowledges mixed/"
        "conflicting evidence and reaches a qualified or majority-based conclusion -- that is correct "
        "integration.\n"
        "Answer phi_er=0 if the reasoning integrates the evidence correctly.\n"
        'Reply with only: {"phi_er": 1} or {"phi_er": 0}.\n'
    ),
]

SPECS = [
    ("temporal_reasoning_failure", TEMPORAL_VARIANTS, "phi_tr"),
    ("evidence_reasoning_failure", EVIDENCE_VARIANTS, "phi_er"),
]


def build_user(metric: str, row: dict[str, Any], evidence: list[dict[str, str]]) -> str:
    reasoning = str(row.get("analysis_text") or "")
    ev_lines = "\n".join(f"- {e['text']}" for e in evidence) if evidence else "(no evidence provided)"
    if metric == "temporal_reasoning_failure":
        claim = str(row.get("claim") or "")
        return f"CLAIM:\n{claim}\n\nEVIDENCE:\n{ev_lines}\n\nREASONING:\n{reasoning}\n\nReturn only JSON."
    return f"EVIDENCE:\n{ev_lines}\n\nREASONING:\n{reasoning}\n\nReturn only JSON."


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
    out = []
    for item in obj:
        if isinstance(item, dict):
            out.append({"id": str(item.get("id", "")), "text": str(item.get("text", ""))})
    return out


def run_metric(metric: str, variants: list[str], field: str, rows: list[dict[str, Any]]) -> Path:
    out_path = _PROMPT_SENSITIVITY_DIR / "reasoning" / f"{metric}_tightened.csv"
    fieldnames = ["claim_id", "claim", "variant", field, "raw", "error"]
    total = len(rows) * len(variants)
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
                        label=f"{metric}_tightened",
                        attempts=3,
                        retry_sleep_s=2.0,
                    )
                    val = parse_binary_int_key(content, field)
                    writer.writerow(
                        {"claim_id": row["claim_id"], "claim": row["claim"], "variant": variant, field: val, "raw": content, "error": ""}
                    )
                except Exception as e:  # noqa: BLE001
                    writer.writerow(
                        {"claim_id": row["claim_id"], "claim": row["claim"], "variant": variant, field: "unknown", "raw": "", "error": f"{type(e).__name__}: {e}"}
                    )
                if done % 25 == 0 or done == total:
                    print(f"[{metric}] {done}/{total}", flush=True)
    print(f"Wrote: {out_path.resolve()}", flush=True)
    return out_path


def analyze(metric: str, out_path: Path, field: str) -> dict[str, Any]:
    by_claim: dict[str, dict[int, int]] = {}
    n_errors = 0
    with out_path.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            if row.get("error") or row.get(field) in ("", "unknown"):
                n_errors += 1
                continue
            by_claim.setdefault(row["claim_id"], {})[int(row["variant"])] = int(float(row[field]))
    complete = [v for v in by_claim.values() if len(v) == 3]
    kappa_rows = [[v[1], v[2], v[3]] for v in complete]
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
    for metric, variants, field in SPECS:
        out_path = run_metric(metric, variants, field, rows)
        summaries[metric] = analyze(metric, out_path, field)
    elapsed = time.time() - t0

    summary_path = _PROMPT_SENSITIVITY_DIR / "reasoning" / "tightened_summary.json"
    summary_path.write_text(json.dumps(summaries, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summaries, indent=2))
    print(f"Done in {elapsed:.1f}s. Wrote: {summary_path.resolve()}", flush=True)


if __name__ == "__main__":
    main()
