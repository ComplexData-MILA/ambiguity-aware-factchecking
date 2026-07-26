#!/usr/bin/env python3
"""LLM-judge agreement study on a LiveFact-500 subsample.

Addresses reviewers tKGD/Tpmi: "Many metrics depend on LLM-as-judge scoring...
Can the authors report agreement across multiple judge models, prompt
variants, and a small human validation set?"

Design
------
Sample: 100 claims drawn from data/experiments/livefact/veracity_slice_500.jsonl
+ livefact_claims_slice_500_metadata.csv, stratified with oversampling toward
the "ambiguous" ground truth (LiveFact's own real/fake/ambiguous label), ~50/25/25,
seed 42 -- LiveFact is the one dataset in this project with an explicit
ambiguity label to validate judge scores against.

Two judge tasks (the ones reviewers named directly):
  1. claim_ambiguity        -- unified 0-1 ambiguity score + low/mid/high level.
  2. evidence_contradiction -- per-evidence-item SUPPORT/CONTRADICT/UNRELATED
     label, aggregated with the existing compute_evidence_contradiction()
     from src.input_layer.evidence.evidence_contradiction. Uses LiveFact's own
     evidence (article titles + shared event context), not Veracity's
     retrieved evidence -- this study measures judge reliability in general,
     independent of any one system's retrieval, so it does not block on the
     in-flight veracity_run_500 batch.

Default judges: llama3.1:8b, qwen2.5:7b-instruct (both local Ollama),
gpt-4o-mini (OpenAI, via OPENAI_API_KEY loaded from the repo-root `env`
file). Override via CLI flags to use other models.
3 prompt variants per task (same semantics, different wording).

Parallelization: ThreadPoolExecutor across claims (and evidence items) within
each (judge, prompt) cell. Judges are processed one at a time in the outer
loop -- the two local Ollama models never run concurrently with each other
(GPU contention), OpenAI calls happen in their own cell and don't compete for
local GPU either way.

Outputs (data/experiments/judge_agreement/):
  sample_100.csv               -- the stratified sample + ground truth
  raw_judgments.jsonl          -- one row per (claim_id, task, judge, prompt[, evidence_idx])
  human_annotation_subset.csv  -- ~35-claim template for human/proxy ratings

Resumable: raw_judgments.jsonl is checkpointed incrementally; reruns skip
already-completed (claim_id, task, judge, prompt[, evidence_idx]) keys.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import re
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from dotenv import load_dotenv  # noqa: E402

from src.input_layer.evidence.evidence_contradiction import (  # noqa: E402
    ALLOWED_LABELS,
    compute_evidence_contradiction,
)

EXP = REPO / "data" / "experiments" / "livefact"
OUT_DIR = REPO / "data" / "experiments" / "judge_agreement"
LOG_DIR = OUT_DIR / "_logs"

VERACITY_SLICE = EXP / "veracity_slice_500.jsonl"
METADATA_CSV = EXP / "livefact_claims_slice_500_metadata.csv"

SAMPLE_CSV = OUT_DIR / "sample_100.csv"
RAW_JSONL = OUT_DIR / "raw_judgments.jsonl"
HUMAN_CSV = OUT_DIR / "human_annotation_subset.csv"

SEED = 42
STRATA_TARGET = {"ambiguous": 50, "fake": 25, "real": 25}
EVIDENCE_CAP = 5

DEFAULT_OLLAMA_JUDGES = {
    "llama3.1:8b": {"kind": "ollama", "base_url": os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434")},
    "qwen2.5:7b-instruct": {"kind": "ollama", "base_url": os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434")},
}
DEFAULT_OPENAI_JUDGES = {
    "gpt-4o-mini": {"kind": "openai"},
}
JUDGES = {**DEFAULT_OLLAMA_JUDGES, **DEFAULT_OPENAI_JUDGES}

logger = logging.getLogger("judge_agreement")


# --------------------------------------------------------------------------- #
# Prompts
# --------------------------------------------------------------------------- #

CLAIM_AMBIGUITY_PROMPTS: dict[str, str] = {
    "v1_direct": (
        "You are a strict claim ambiguity judge for fact-checking.\n"
        "Given a CLAIM, rate how ambiguous it is on a scale from 0 (fully clear "
        "and unambiguous, a single careful reader could only interpret it one "
        "way) to 1 (highly ambiguous -- vague wording, missing temporal or "
        "geographic context, or open to multiple interpretations).\n"
        "You MUST return ONLY valid JSON with exactly two keys: "
        '"ambiguity_score" (a float in [0,1]) and "level" (one of "low", "mid", "high").\n'
        "No extra keys. No markdown. No code fences. No explanations.\n"
        "Example: {\"ambiguity_score\": 0.72, \"level\": \"high\"}"
    ),
    "v2_interpretive_uncertainty": (
        "You are auditing a fact-checking claim for interpretive uncertainty.\n"
        "Read the CLAIM and estimate how much room there is for two careful, "
        "well-informed readers to disagree about exactly what it asserts -- "
        "because of vague quantifiers, unstated time frames, unstated "
        "locations, or words with more than one plausible meaning in context.\n"
        "Score this uncertainty from 0.0 (no real room for disagreement) to "
        "1.0 (substantial room for disagreement).\n"
        "Return ONLY valid JSON: {\"ambiguity_score\": <float 0-1>, \"level\": "
        '"low"|"mid"|"high"}. No other text.'
    ),
    "v3_would_two_factcheckers_agree": (
        "Task: claim clarity assessment.\n"
        "Suppose two independent, competent fact-checkers each read this CLAIM "
        "on its own (no extra context) and had to write down, in their own "
        "words, exactly what needs to be verified. Would they end up writing "
        "down the same thing?\n"
        "If yes, the claim is unambiguous (score near 0). If they would likely "
        "diverge -- because of vague scope, missing dates/places, or "
        "double-meaning words -- the claim is ambiguous (score near 1).\n"
        "Respond with ONLY this JSON shape, nothing else: "
        '{"ambiguity_score": 0.0-1.0, "level": "low|mid|high"}'
    ),
}

# v1 reuses the exact wording from src/input_layer/evidence/evidence_contradiction.py
# (judge_relation_with_ollama), so this study's baseline arm is literally the
# prompt already shipped in the pipeline.
EVIDENCE_RELATION_PROMPTS: dict[str, str] = {
    "v1_pipeline_original": (
        "You are a strict fact-checking relation judge.\n"
        "Given a CLAIM and an EVIDENCE chunk, label the evidence as:\n"
        "- SUPPORT: evidence directly supports the claim.\n"
        "- CONTRADICT: evidence directly contradicts the claim.\n"
        "- UNRELATED: evidence is not relevant to verifying the claim.\n"
        "You MUST return ONLY valid JSON with exactly one key: label.\n"
        "Allowed labels: SUPPORT, CONTRADICT, UNRELATED.\n"
        "No extra keys. No markdown. No code fences. No explanations.\n"
        "Examples (follow EXACTLY):\n"
        '{"label":"SUPPORT"}\n'
        '{"label":"CONTRADICT"}\n'
        '{"label":"UNRELATED"}'
    ),
    "v2_verifier_stance": (
        "You are simulating a single piece of evidence's stance toward a claim "
        "during fact verification.\n"
        "Given a CLAIM and one EVIDENCE item, decide whether that evidence, "
        "read on its own, backs the claim up (SUPPORT), pushes against it "
        "(CONTRADICT), or has no real bearing on judging it (UNRELATED).\n"
        "Output strictly: {\"label\": \"SUPPORT\"} or {\"label\": \"CONTRADICT\"} "
        'or {"label": "UNRELATED"}. Nothing else -- no reasoning, no markdown.'
    ),
    "v3_courtroom_framing": (
        "Courtroom framing: the CLAIM is the assertion on trial. The EVIDENCE "
        "item is one exhibit.\n"
        "Would this exhibit, presented alone, help the prosecution prove the "
        "claim true (SUPPORT), help the defense prove it false (CONTRADICT), "
        "or would the judge rule it irrelevant to this specific claim "
        "(UNRELATED)?\n"
        'Answer with only JSON of the form {"label": "SUPPORT"|"CONTRADICT"|"UNRELATED"}.'
    ),
}


# --------------------------------------------------------------------------- #
# Model calls
# --------------------------------------------------------------------------- #

def _ollama_chat(system: str, user: str, *, model: str, base_url: str, timeout_s: float = 60.0) -> str:
    url = f"{base_url.rstrip('/')}/api/chat"
    payload = {
        "model": model,
        "stream": False,
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        "options": {"temperature": 0},
    }
    req = urllib.request.Request(
        url, data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"}, method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        raw = resp.read().decode("utf-8", errors="replace")
    outer = json.loads(raw)
    return str(outer["message"]["content"])


def _openai_chat(system: str, user: str, *, model: str, api_key: str, timeout_s: float = 60.0) -> str:
    url = "https://api.openai.com/v1/chat/completions"
    payload = {
        "model": model,
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        "temperature": 0,
    }
    req = urllib.request.Request(
        url, data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        raw = resp.read().decode("utf-8", errors="replace")
    outer = json.loads(raw)
    return str(outer["choices"][0]["message"]["content"])


def _call_judge(system: str, user: str, *, judge: str, timeout_s: float = 60.0, attempts: int = 3) -> str:
    cfg = JUDGES[judge]
    last_err: Exception | None = None
    for attempt in range(1, attempts + 1):
        try:
            if cfg["kind"] == "ollama":
                return _ollama_chat(system, user, model=judge, base_url=cfg["base_url"], timeout_s=timeout_s)
            api_key = os.environ.get("OPENAI_API_KEY")
            if not api_key:
                raise RuntimeError("OPENAI_API_KEY not set (check repo-root `env` file)")
            return _openai_chat(system, user, model=judge, api_key=api_key, timeout_s=timeout_s)
        except (urllib.error.URLError, RuntimeError, ValueError, KeyError) as e:
            last_err = e
            if attempt < attempts:
                time.sleep(1.5 * attempt)
    raise ConnectionError(f"{judge} failed after {attempts} attempts: {last_err}")


def _parse_json_field(content: str, key: str) -> dict[str, Any]:
    try:
        obj = json.loads(content)
        if isinstance(obj, dict) and key in obj:
            return obj
    except Exception:
        pass
    m = re.search(r"\{[^{}]*\}", content, re.DOTALL)
    if m:
        try:
            obj = json.loads(m.group(0))
            if isinstance(obj, dict) and key in obj:
                return obj
        except Exception:
            pass
    raise ValueError(f"Could not parse JSON with key {key!r} from: {content!r}")


# --------------------------------------------------------------------------- #
# Judge tasks
# --------------------------------------------------------------------------- #

def judge_claim_ambiguity(claim: str, *, judge: str, prompt_variant: str) -> dict[str, Any]:
    system = CLAIM_AMBIGUITY_PROMPTS[prompt_variant]
    user = f"CLAIM:\n{claim}\n\nReturn only the JSON."
    content = _call_judge(system, user, judge=judge)
    obj = _parse_json_field(content, "ambiguity_score")
    score = float(obj["ambiguity_score"])
    score = max(0.0, min(1.0, score))
    level = str(obj.get("level", "")).strip().lower()
    if level not in ("low", "mid", "high"):
        level = "low" if score < 0.33 else ("mid" if score < 0.66 else "high")
    return {"ambiguity_score": score, "level": level, "raw_preview": content[:200]}


def judge_evidence_relation(claim: str, evidence_text: str, *, judge: str, prompt_variant: str) -> dict[str, Any]:
    system = EVIDENCE_RELATION_PROMPTS[prompt_variant]
    user = f"CLAIM:\n{claim}\n\nEVIDENCE:\n{evidence_text}\n\nReturn only the JSON."
    content = _call_judge(system, user, judge=judge)
    obj = _parse_json_field(content, "label")
    label = str(obj["label"]).strip().upper()
    if label not in ALLOWED_LABELS:
        m = re.search(r"\b(SUPPORT|CONTRADICT|UNRELATED)\b", content.upper())
        if not m:
            raise ValueError(f"Unusable label from {judge}: {content!r}")
        label = m.group(1)
    return {"label": label, "raw_preview": content[:200]}


# --------------------------------------------------------------------------- #
# Sample construction
# --------------------------------------------------------------------------- #

def build_sample(n_total: int, strata_target: dict[str, int], seed: int):
    import pandas as pd

    if not VERACITY_SLICE.exists():
        raise SystemExit(f"Missing {VERACITY_SLICE}; run prepare_livefact_slice.py first.")
    if not METADATA_CSV.exists():
        raise SystemExit(f"Missing {METADATA_CSV}; run prepare_livefact_slice.py first.")

    veracity_rows = [json.loads(line) for line in VERACITY_SLICE.read_text(encoding="utf-8").splitlines() if line.strip()]
    veracity_by_id = {r["id"]: r for r in veracity_rows}
    meta = pd.read_csv(METADATA_CSV)

    meta["livefact_label"] = meta["livefact_label"].str.strip().str.lower()
    parts = []
    for stratum, target in strata_target.items():
        pool = meta[meta["livefact_label"] == stratum]
        take = min(target, len(pool))
        if take < target:
            logger.warning("Stratum %r only has %d rows (< target %d)", stratum, len(pool), target)
        parts.append(pool.sample(n=take, random_state=seed))
    sample = pd.concat(parts).sort_values("id").reset_index(drop=True)

    def evidence_titles(raw: str, cap: int) -> list[dict[str, str]]:
        try:
            items = json.loads(raw)
        except Exception:
            return []
        out = []
        for i, item in enumerate(items[:cap]):
            title = str(item.get("title", "")).strip()
            source = str(item.get("source", "")).strip()
            if title:
                out.append({"id": f"e{i}", "text": f"{title} ({source})" if source else title})
        return out

    rows = []
    for _, r in sample.iterrows():
        cid = r["id"]
        v = veracity_by_id.get(cid, {})
        ev_items = evidence_titles(r["evidence"], EVIDENCE_CAP)
        rows.append({
            "claim_id": cid,
            "claim": v.get("claim", ""),
            "context": r.get("context", ""),
            "livefact_label": r["livefact_label"],
            "ground_truth_ambiguous": r["livefact_label"] == "ambiguous",
            "veracity_label": v.get("label", ""),
            "evidence_json": json.dumps(ev_items, ensure_ascii=False),
            "n_evidence_used": len(ev_items),
        })
    out_df = pd.DataFrame(rows)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(SAMPLE_CSV, index=False)
    logger.info("Wrote sample (%d claims) -> %s", len(out_df), SAMPLE_CSV)
    return out_df


def load_sample():
    import pandas as pd
    if not SAMPLE_CSV.exists():
        return build_sample(100, STRATA_TARGET, SEED)
    return pd.read_csv(SAMPLE_CSV)


def build_human_subset(sample_df, n: int, seed: int):
    if HUMAN_CSV.exists():
        logger.info("Human annotation template already exists -> %s (not overwriting)", HUMAN_CSV)
        return
    sub = sample_df.sample(n=min(n, len(sample_df)), random_state=seed).sort_values("claim_id")
    rows = []
    for _, r in sub.iterrows():
        rows.append({
            "claim_id": r["claim_id"],
            "claim": r["claim"],
            "context": r["context"],
            "evidence_json": r["evidence_json"],
            "livefact_label": r["livefact_label"],
            "human_ambiguity_0to2": "",
            "human_contradiction_0to1": "",
            "rated_by": "",
            "notes": "",
        })
    import pandas as pd
    pd.DataFrame(rows).to_csv(HUMAN_CSV, index=False)
    logger.info("Wrote human annotation template (%d claims) -> %s", len(rows), HUMAN_CSV)


# --------------------------------------------------------------------------- #
# Checkpointed raw-judgment store
# --------------------------------------------------------------------------- #

def _row_key(row: dict[str, Any]) -> tuple:
    return (row["claim_id"], row["task"], row["judge"], row["prompt_variant"], row.get("evidence_idx", -1))


def load_done_keys() -> set[tuple]:
    if not RAW_JSONL.exists():
        return set()
    done = set()
    with RAW_JSONL.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except Exception:
                continue
            done.add(_row_key(row))
    return done


def append_rows(rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with RAW_JSONL.open("a", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())


# --------------------------------------------------------------------------- #
# Run
# --------------------------------------------------------------------------- #

def run_claim_ambiguity_cell(sample_df, judge: str, prompt_variant: str, done: set[tuple], jobs: int, save_every: int) -> None:
    todo = []
    for _, r in sample_df.iterrows():
        key = (r["claim_id"], "claim_ambiguity", judge, prompt_variant, -1)
        if key not in done:
            todo.append(r)
    if not todo:
        logger.info("[claim_ambiguity | %s | %s] nothing to do", judge, prompt_variant)
        return
    logger.info("[claim_ambiguity | %s | %s] %d claims to score", judge, prompt_variant, len(todo))

    buf: list[dict[str, Any]] = []
    t0 = time.time()

    def _work(r):
        try:
            out = judge_claim_ambiguity(r["claim"], judge=judge, prompt_variant=prompt_variant)
            return {"claim_id": r["claim_id"], "task": "claim_ambiguity", "judge": judge,
                     "prompt_variant": prompt_variant, "evidence_idx": -1,
                     "ambiguity_score": out["ambiguity_score"], "level": out["level"],
                     "raw_preview": out["raw_preview"], "error": None}
        except Exception as e:  # noqa: BLE001
            return {"claim_id": r["claim_id"], "task": "claim_ambiguity", "judge": judge,
                     "prompt_variant": prompt_variant, "evidence_idx": -1,
                     "ambiguity_score": None, "level": None, "raw_preview": None, "error": str(e)}

    with ThreadPoolExecutor(max_workers=jobs) as ex:
        futures = [ex.submit(_work, r) for r in todo]
        n_done = 0
        for fut in as_completed(futures):
            buf.append(fut.result())
            n_done += 1
            if len(buf) >= save_every:
                append_rows(buf)
                buf = []
            if n_done % 20 == 0 or n_done == len(todo):
                logger.info("[claim_ambiguity | %s | %s] %d/%d (%.1fs)", judge, prompt_variant, n_done, len(todo), time.time() - t0)
    append_rows(buf)


def run_evidence_contradiction_cell(sample_df, judge: str, prompt_variant: str, done: set[tuple], jobs: int, save_every: int) -> None:
    item_tasks = []
    for _, r in sample_df.iterrows():
        try:
            ev_items = json.loads(r["evidence_json"])
        except Exception:
            ev_items = []
        for idx, item in enumerate(ev_items):
            key = (r["claim_id"], "evidence_contradiction", judge, prompt_variant, idx)
            if key not in done:
                item_tasks.append((r["claim_id"], r["claim"], idx, item))
    if not item_tasks:
        logger.info("[evidence_contradiction | %s | %s] nothing to do", judge, prompt_variant)
        return
    logger.info("[evidence_contradiction | %s | %s] %d evidence items to label", judge, prompt_variant, len(item_tasks))

    buf: list[dict[str, Any]] = []
    t0 = time.time()

    def _work(task):
        claim_id, claim, idx, item = task
        try:
            out = judge_evidence_relation(claim, item.get("text", ""), judge=judge, prompt_variant=prompt_variant)
            return {"claim_id": claim_id, "task": "evidence_contradiction", "judge": judge,
                     "prompt_variant": prompt_variant, "evidence_idx": idx,
                     "evidence_item_id": item.get("id"), "label": out["label"],
                     "raw_preview": out["raw_preview"], "error": None}
        except Exception as e:  # noqa: BLE001
            return {"claim_id": claim_id, "task": "evidence_contradiction", "judge": judge,
                     "prompt_variant": prompt_variant, "evidence_idx": idx,
                     "evidence_item_id": item.get("id"), "label": None,
                     "raw_preview": None, "error": str(e)}

    with ThreadPoolExecutor(max_workers=jobs) as ex:
        futures = [ex.submit(_work, t) for t in item_tasks]
        n_done = 0
        for fut in as_completed(futures):
            buf.append(fut.result())
            n_done += 1
            if len(buf) >= save_every:
                append_rows(buf)
                buf = []
            if n_done % 50 == 0 or n_done == len(item_tasks):
                logger.info("[evidence_contradiction | %s | %s] %d/%d (%.1fs)", judge, prompt_variant, n_done, len(item_tasks), time.time() - t0)
    append_rows(buf)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks", nargs="+", choices=["claim_ambiguity", "evidence_contradiction"],
                         default=["claim_ambiguity", "evidence_contradiction"])
    parser.add_argument(
        "--ollama-judges",
        nargs="+",
        default=list(DEFAULT_OLLAMA_JUDGES),
        help="Local Ollama model names (space-separated).",
    )
    parser.add_argument(
        "--openai-judges",
        nargs="+",
        default=list(DEFAULT_OPENAI_JUDGES),
        help="OpenAI model names (space-separated).",
    )
    parser.add_argument(
        "--judges",
        nargs="+",
        default=None,
        help="Optional subset from the combined Ollama+OpenAI judge lists.",
    )
    parser.add_argument("--jobs-local", type=int, default=8)
    parser.add_argument("--jobs-openai", type=int, default=16)
    parser.add_argument("--save-every", type=int, default=20)
    parser.add_argument("--human-subset-n", type=int, default=35)
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                         format="%(asctime)s %(levelname)s: %(message)s")

    load_dotenv(REPO / "env", override=False)
    load_dotenv(REPO / ".env", override=False)

    global JUDGES
    ollama_base = os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434")
    JUDGES = {
        **{name: {"kind": "ollama", "base_url": ollama_base} for name in args.ollama_judges},
        **{name: {"kind": "openai"} for name in args.openai_judges},
    }
    if args.judges is None:
        selected_judges = list(JUDGES)
    else:
        unknown = [name for name in args.judges if name not in JUDGES]
        if unknown:
            raise SystemExit(
                f"Unknown judge(s): {unknown}. Provide them via --ollama-judges or --openai-judges."
            )
        selected_judges = args.judges

    sample_df = load_sample()
    build_human_subset(sample_df, args.human_subset_n, SEED)

    for judge in selected_judges:
        jobs = args.jobs_local if JUDGES[judge]["kind"] == "ollama" else args.jobs_openai
        prompt_sets = {
            "claim_ambiguity": CLAIM_AMBIGUITY_PROMPTS,
            "evidence_contradiction": EVIDENCE_RELATION_PROMPTS,
        }
        for task in args.tasks:
            for prompt_variant in prompt_sets[task]:
                done = load_done_keys()
                if task == "claim_ambiguity":
                    run_claim_ambiguity_cell(sample_df, judge, prompt_variant, done, jobs, args.save_every)
                else:
                    run_evidence_contradiction_cell(sample_df, judge, prompt_variant, done, jobs, args.save_every)

    logger.info("Done. Raw judgments -> %s", RAW_JSONL)


if __name__ == "__main__":
    main()
