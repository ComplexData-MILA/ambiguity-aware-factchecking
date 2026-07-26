#!/usr/bin/env python3
"""Native pipeline judge-agreement run on sample_100.csv.

This script uses the existing metric implementations in src/input_layer and
src/output_layer (same prompt logic as pipeline modules) for Ollama judges.
It also supports OpenAI judges through a fallback prompt-based scorer so mixed
judge sets can run in one experiment.

Outputs are isolated in a custom output directory and do not overwrite existing
judge_agreement artifacts.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import random
import re
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import pandas as pd
from dotenv import load_dotenv

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from src.input_layer.evidence.evidence_contradiction import (  # noqa: E402
    compute_evidence_contradiction,
    label_evidence_with_ollama,
)
from src.input_layer.semantic.lexical_polysemy import analyze_lexical_polysemy  # noqa: E402
from src.input_layer.semantic.vagueness import analyze_vagueness  # noqa: E402
from src.input_layer.specification.geographic_underspecification import (  # noqa: E402
    GeographicConfig,
    GeographicUnderspecificationScorer,
)
from src.input_layer.specification.temporal_underspecification import (  # noqa: E402
    TemporalConfig,
    TemporalUnderspecificationScorer,
)
from src.output_layer.grounding.false_attribution import audit_phantom_citations_with_ollama  # noqa: E402
from src.output_layer.grounding.instruction_ambuguity import (  # noqa: E402
    judge_task_instruction_ambiguity_with_ollama,
)
from src.output_layer.reasoning.ambuguity_awarness_failure import (  # noqa: E402
    judge_abstention_with_ollama,
)
from src.output_layer.reasoning.evidence_reasoning_failure import (  # noqa: E402
    judge_evidence_reasoning_failure_with_ollama,
)
from src.output_layer.reasoning.internal_contradiction import (  # noqa: E402
    judge_internal_contradiction_with_ollama,
)
from src.output_layer.reasoning.temporal_reasonoing_failure import (  # noqa: E402
    judge_temporal_reasoning_failure_with_ollama,
)

logger = logging.getLogger("pipeline_judge_agreement_native")

DEFAULT_SAMPLE = REPO / "data" / "experiments" / "judge_agreement" / "sample_100.csv"
DEFAULT_OUT = REPO / "data" / "experiments" / "pipeline_judge_agreement_native"
DEFAULT_OLLAMA_JUDGES = ["llama3.1:8b", "llama3.1:70b", "llama3.2:3b"]
DEFAULT_OPENAI_JUDGES: list[str] = []
TASKS = ["claim_ambiguity", "evidence_ambiguity", "grounding_ambiguity", "reasoning_ambiguity"]
JUDGE_CONFIGS: dict[str, dict[str, str]] = {}

GROUNDING_PROTOCOL = (
    "After providing all your analysis steps, summarize your analysis and state a score from 0 to 100,\n"
    "where 0 represents definitively false and 100 represents definitively true, in the following JSON format:\n"
    "{\n"
    '    "veracity_score": <integer between 0 and 100>,\n'
    '    "analysis": "<detailed analysis text>"\n'
    "}\n\n"
    "Important formatting rules:\n"
    "1. Provide ONLY the JSON object, no additional text\n"
    "2. Ensure all special characters in the analysis text are properly escaped\n"
    "3. The analysis field should be a single line with newlines represented as \\n\n"
    "4. Do not include any control characters\n"
)


def _level_from_score(score: float) -> str:
    if score < 1.0 / 3.0:
        return "low"
    if score < 2.0 / 3.0:
        return "mid"
    return "high"


def _normalize_level(level: str, score: float) -> str:
    low = (level or "").strip().lower()
    if low == "medium":
        return "mid"
    if low in {"low", "mid", "high"}:
        return low
    return _level_from_score(score)


def _parse_evidence_json(raw: str) -> list[dict[str, str]]:
    s = (raw or "").strip()
    if not s:
        return []
    try:
        obj = json.loads(s)
    except Exception:
        return []
    out = []
    if isinstance(obj, list):
        for item in obj:
            if not isinstance(item, dict):
                continue
            text = str(item.get("text", "")).strip()
            if not text:
                continue
            out.append({"id": str(item.get("id", "")), "text": text})
    return out


def _safe_name(name: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9._-]+", "_", name.strip())
    return slug or "judge"


def _judge_kind(judge: str) -> str:
    return JUDGE_CONFIGS.get(judge, {}).get("kind", "ollama")


def _openai_chat(
    system: str,
    user: str,
    *,
    model: str,
    timeout_s: float = 90.0,
    max_retries: int = 8,
    min_backoff_s: float = 2.0,
    max_backoff_s: float = 45.0,
) -> str:
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY is not set")
    url = "https://api.openai.com/v1/chat/completions"
    payload = {
        "model": model,
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        "temperature": 0,
    }
    attempt = 0
    while True:
        attempt += 1
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                raw = resp.read().decode("utf-8", errors="replace")
            outer = json.loads(raw)
            return str(outer["choices"][0]["message"]["content"])
        except urllib.error.HTTPError as e:
            status = int(getattr(e, "code", 0) or 0)
            body = ""
            try:
                if hasattr(e, "read"):
                    body = e.read().decode("utf-8", errors="replace")
            except Exception:
                body = ""
            # Retry transient/rate-limit/service errors.
            retryable = status in {408, 409, 429, 500, 502, 503, 504}
            if (not retryable) or attempt > max_retries:
                extra = f" | body={body[:280]}" if body else ""
                raise RuntimeError(f"OpenAI HTTP {status} after {attempt} attempt(s){extra}") from e
            sleep_s = min(max_backoff_s, min_backoff_s * (2 ** (attempt - 1))) + random.uniform(0.0, 0.8)
            logger.warning(
                "OpenAI retry %d/%d for model=%s after HTTP %d (sleep %.1fs)",
                attempt,
                max_retries,
                model,
                status,
                sleep_s,
            )
            time.sleep(sleep_s)
        except Exception as e:  # noqa: BLE001
            if attempt > max_retries:
                raise RuntimeError(f"OpenAI request failed after {attempt} attempt(s): {e}") from e
            sleep_s = min(max_backoff_s, min_backoff_s * (2 ** (attempt - 1))) + random.uniform(0.0, 0.8)
            logger.warning(
                "OpenAI retry %d/%d for model=%s after %s (sleep %.1fs)",
                attempt,
                max_retries,
                model,
                type(e).__name__,
                sleep_s,
            )
            time.sleep(sleep_s)


def _parse_json_with_key(content: str, key: str) -> dict[str, Any]:
    try:
        obj = json.loads(content)
        if isinstance(obj, dict) and key in obj:
            return obj
    except Exception:
        pass
    m = re.search(r"\{.*\}", content, re.DOTALL)
    if not m:
        raise ValueError(f"Could not parse JSON with key {key!r}")
    obj = json.loads(m.group(0))
    if not isinstance(obj, dict) or key not in obj:
        raise ValueError(f"Could not parse JSON with key {key!r}")
    return obj


def _openai_task_score(
    *,
    model: str,
    task: str,
    claim: str,
    evidence_json: str,
    analysis: str,
    verdict: str,
) -> tuple[float, str, dict[str, Any]]:
    base = (
        "You are a strict ambiguity judge for fact-checking. "
        "Return only JSON and do not include any other text."
    )
    if task == "claim_ambiguity":
        system = (
            base
            + ' Output schema: {"claim_ambiguity_score": float[0,1], "level": "low|mid|high",'
            + ' "vagueness": float[0,1], "polysemy": float[0,1],'
            + ' "temporal_underspecification": float[0,1], "geo_underspecification": float[0,1]}.'
        )
        user = f"CLAIM:\n{claim}\n\nScore only claim ambiguity."
        obj = _parse_json_with_key(_openai_chat(system, user, model=model), "claim_ambiguity_score")
        score = max(0.0, min(1.0, float(obj["claim_ambiguity_score"])))
        level = _normalize_level(str(obj.get("level", "")), score)
        details = {
            "vagueness": float(obj.get("vagueness", score)),
            "polysemy": float(obj.get("polysemy", score)),
            "temporal": float(obj.get("temporal_underspecification", score)),
            "geo": float(obj.get("geo_underspecification", score)),
            "backend": "openai_fallback",
        }
        return score, level, details
    if task == "evidence_ambiguity":
        system = base + ' Output schema: {"evidence_ambiguity_score": float[0,1], "level": "low|mid|high"}.'
        user = f"CLAIM:\n{claim}\n\nEVIDENCE_JSON:\n{evidence_json}\n\nScore evidence ambiguity."
        obj = _parse_json_with_key(_openai_chat(system, user, model=model), "evidence_ambiguity_score")
        score = max(0.0, min(1.0, float(obj["evidence_ambiguity_score"])))
        level = _normalize_level(str(obj.get("level", "")), score)
        return score, level, {"backend": "openai_fallback"}
    if task == "grounding_ambiguity":
        system = (
            base
            + ' Output schema: {"grounding_ambiguity_score": float[0,1], "level": "low|mid|high",'
            + ' "false_attribution": float[0,1], "instruction_ambiguity": float[0,1]}.'
        )
        user = (
            f"CLAIM:\n{claim}\n\nEVIDENCE_JSON:\n{evidence_json}\n\nSYSTEM_ANALYSIS:\n{analysis}\n\n"
            f"SYSTEM_VERDICT_SCORE_0_100:\n{verdict}\n\nScore grounding ambiguity."
        )
        obj = _parse_json_with_key(_openai_chat(system, user, model=model), "grounding_ambiguity_score")
        score = max(0.0, min(1.0, float(obj["grounding_ambiguity_score"])))
        level = _normalize_level(str(obj.get("level", "")), score)
        details = {
            "false_attribution": float(obj.get("false_attribution", score)),
            "instruction_ambiguity": float(obj.get("instruction_ambiguity", score)),
            "backend": "openai_fallback",
        }
        return score, level, details
    if task == "reasoning_ambiguity":
        system = (
            base
            + ' Output schema: {"reasoning_ambiguity_score": float[0,1], "level": "low|mid|high",'
            + ' "ambiguity_awareness_failure": float[0,1], "evidence_reasoning_failure": float[0,1],'
            + ' "internal_contradiction": float[0,1], "temporal_reasoning_failure": float[0,1]}.'
        )
        user = (
            f"CLAIM:\n{claim}\n\nEVIDENCE_JSON:\n{evidence_json}\n\nSYSTEM_ANALYSIS:\n{analysis}\n\n"
            f"SYSTEM_VERDICT_SCORE_0_100:\n{verdict}\n\nScore reasoning ambiguity."
        )
        obj = _parse_json_with_key(_openai_chat(system, user, model=model), "reasoning_ambiguity_score")
        score = max(0.0, min(1.0, float(obj["reasoning_ambiguity_score"])))
        level = _normalize_level(str(obj.get("level", "")), score)
        details = {
            "ambiguity_awareness_failure": float(obj.get("ambiguity_awareness_failure", score)),
            "evidence_reasoning_failure": float(obj.get("evidence_reasoning_failure", score)),
            "internal_contradiction": float(obj.get("internal_contradiction", score)),
            "temporal_reasoning_failure": float(obj.get("temporal_reasoning_failure", score)),
            "backend": "openai_fallback",
        }
        return score, level, details
    raise ValueError(f"Unknown task for OpenAI scoring: {task}")


def _proxy_veracity_score(label: str) -> int:
    v = (label or "").strip().upper()
    if v in {"SUPPORTS", "SUPPORTED", "TRUE", "REAL"}:
        return 100
    if v in {"REFUTES", "REFUTED", "FALSE", "FAKE"}:
        return 0
    return 50


def _resolve_analysis_and_verdict(row: pd.Series, *, proxy_output_from_sample: bool) -> tuple[str | None, str | None]:
    analysis = str(row.get("analysis_text", "") or "").strip()
    verdict = str(row.get("veracity_score", "") or "").strip()
    if analysis and verdict:
        return analysis, verdict
    if not proxy_output_from_sample:
        return None, None
    analysis_proxy = str(row.get("context", "") or "").strip()
    label = str(row.get("veracity_label", "") or "")
    verdict_proxy = str(_proxy_veracity_score(label))
    if not analysis_proxy:
        return None, None
    return analysis_proxy, verdict_proxy


def _judge_claim_native(row: pd.Series, *, model: str, base_url: str) -> tuple[float, str, dict[str, Any]]:
    if _judge_kind(model) == "openai":
        claim = str(row.get("claim", "")).strip()
        return _openai_task_score(
            model=model,
            task="claim_ambiguity",
            claim=claim,
            evidence_json="",
            analysis="",
            verdict="",
        )
    claim = str(row.get("claim", "")).strip()
    vag = analyze_vagueness(claim)["score"]
    poly = analyze_lexical_polysemy(
        claim,
        ollama_model=model,
        ollama_base_url=base_url,
    )["claim_level_score"]
    temp = TemporalUnderspecificationScorer(
        TemporalConfig(use_llm_judge=True, ollama_model=model, ollama_base_url=base_url)
    ).analyze(claim).temporal_underspecification
    geo = GeographicUnderspecificationScorer(
        GeographicConfig(use_llm_judge=True, ollama_model=model, ollama_base_url=base_url)
    ).analyze(claim).geographic_underspecification
    score = float((float(vag) + float(poly) + float(temp) + float(geo)) / 4.0)
    level = _level_from_score(score)
    return score, level, {"vagueness": vag, "polysemy": poly, "temporal": temp, "geo": geo}


def _judge_evidence_native(row: pd.Series, *, model: str, base_url: str) -> tuple[float, str, dict[str, Any]]:
    claim = str(row.get("claim", "")).strip()
    evidence_json_raw = str(row.get("evidence_json", ""))
    if _judge_kind(model) == "openai":
        return _openai_task_score(
            model=model,
            task="evidence_ambiguity",
            claim=claim,
            evidence_json=evidence_json_raw,
            analysis="",
            verdict="",
        )
    evidence = _parse_evidence_json(str(row.get("evidence_json", "")))
    labeled = label_evidence_with_ollama(
        claim=claim,
        evidence=evidence,
        ollama_base_url=base_url,
        ollama_model=model,
        timeout_s=60.0,
    )
    ec = compute_evidence_contradiction(claim, labeled)
    score = ec.get("evidence_contradiction_score")
    score_val = float(score) if score is not None else 0.0
    level = _normalize_level(str(ec.get("ambiguity_level", "")), score_val)
    return score_val, level, {
        "support_count": ec.get("support_count"),
        "contradict_count": ec.get("contradict_count"),
        "unrelated_count": ec.get("unrelated_count"),
        "relevant_count": ec.get("relevant_count"),
    }


def _judge_grounding_native(
    row: pd.Series,
    *,
    model: str,
    base_url: str,
    proxy_output_from_sample: bool,
) -> tuple[float, str, dict[str, Any]]:
    claim = str(row.get("claim", "")).strip()
    evidence_json_raw = str(row.get("evidence_json", ""))
    evidence = _parse_evidence_json(str(row.get("evidence_json", "")))
    analysis, verdict = _resolve_analysis_and_verdict(row, proxy_output_from_sample=proxy_output_from_sample)
    if analysis is None or verdict is None:
        raise ValueError("grounding_ambiguity requires analysis_text+veracity_score (or --proxy-output-from-sample)")
    if _judge_kind(model) == "openai":
        return _openai_task_score(
            model=model,
            task="grounding_ambiguity",
            claim=claim,
            evidence_json=evidence_json_raw,
            analysis=analysis,
            verdict=verdict,
        )

    false_attr = audit_phantom_citations_with_ollama(
        evidence=evidence,
        model_output=analysis,
        model_reasoning=None,
        extract_if_missing=True,
        ollama_base_url=base_url,
        ollama_model=model,
        timeout_s=90.0,
    )
    system_output = json.dumps({"veracity_score": int(float(verdict)), "analysis": analysis}, ensure_ascii=False)
    instruction = judge_task_instruction_ambiguity_with_ollama(
        system_output=system_output,
        protocol=GROUNDING_PROTOCOL,
        required_fields=("veracity_score", "analysis"),
        allowed_verdict_labels=tuple(str(i) for i in range(101)),
        ollama_base_url=base_url,
        ollama_model=model,
        timeout_s=90.0,
    )
    phi_fa = float(false_attr.get("phi_fa", 0.0))
    phi_ti = float(instruction.get("phi_ti", 0.0))
    score = (phi_fa + phi_ti) / 2.0
    return score, _level_from_score(score), {
        "false_attribution": phi_fa,
        "instruction_ambiguity": phi_ti,
        "n_citations": false_attr.get("n_citations"),
        "phantom_count": false_attr.get("phantom_count"),
        "claim": claim,
    }


def _judge_reasoning_native(
    row: pd.Series,
    *,
    model: str,
    base_url: str,
    proxy_output_from_sample: bool,
) -> tuple[float, str, dict[str, Any]]:
    claim = str(row.get("claim", "")).strip()
    evidence_json_raw = str(row.get("evidence_json", ""))
    evidence = _parse_evidence_json(str(row.get("evidence_json", "")))
    analysis, verdict = _resolve_analysis_and_verdict(row, proxy_output_from_sample=proxy_output_from_sample)
    if analysis is None or verdict is None:
        raise ValueError("reasoning_ambiguity requires analysis_text+veracity_score (or --proxy-output-from-sample)")
    if _judge_kind(model) == "openai":
        return _openai_task_score(
            model=model,
            task="reasoning_ambiguity",
            claim=claim,
            evidence_json=evidence_json_raw,
            analysis=analysis,
            verdict=verdict,
        )

    abstention = judge_abstention_with_ollama(
        claim=claim,
        system_output=analysis,
        ollama_base_url=base_url,
        ollama_model=model,
        timeout_s=90.0,
    )
    er = judge_evidence_reasoning_failure_with_ollama(
        reasoning=analysis,
        evidence=evidence,
        ollama_base_url=base_url,
        ollama_model=model,
        timeout_s=90.0,
    )
    ic = judge_internal_contradiction_with_ollama(
        reasoning=analysis,
        verdict_label=verdict,
        ollama_base_url=base_url,
        ollama_model=model,
        timeout_s=90.0,
    )
    tr = judge_temporal_reasoning_failure_with_ollama(
        claim=claim,
        reasoning=analysis,
        evidence=evidence,
        ollama_base_url=base_url,
        ollama_model=model,
        timeout_s=90.0,
    )
    aa_fail = 1.0 - float(abstention.get("alpha", 0))
    er_fail = float(er.get("phi_er", 0))
    ic_fail = float(ic.get("phi_ic", 0))
    tr_fail = float(tr.get("phi_tr", 0))
    score = (aa_fail + er_fail + ic_fail + tr_fail) / 4.0
    return score, _level_from_score(score), {
        "ambiguity_awareness_failure": aa_fail,
        "evidence_reasoning_failure": er_fail,
        "internal_contradiction": ic_fail,
        "temporal_reasoning_failure": tr_fail,
    }


def _row_key(row: dict[str, Any]) -> tuple[str, str, str, str]:
    return (str(row["claim_id"]), str(row["task"]), str(row["judge"]), str(row["prompt_variant"]))


def load_done_keys(path: Path) -> set[tuple[str, str, str, str]]:
    if not path.exists():
        return set()
    done: set[tuple[str, str, str, str]] = set()
    with path.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            try:
                done.add(_row_key(json.loads(line)))
            except Exception:
                continue
    return done


def append_rows(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())


def run_cell(
    sample_df: pd.DataFrame,
    *,
    task: str,
    judge: str,
    base_url: str,
    raw_jsonl: Path,
    jobs: int,
    save_every: int,
    proxy_output_from_sample: bool,
) -> None:
    prompt_variant = "pipeline_native"
    done = load_done_keys(raw_jsonl)
    todo: list[tuple[int, pd.Series]] = []
    for sample_idx, (_, r) in enumerate(sample_df.iterrows(), start=1):
        key = (str(r["claim_id"]), task, judge, prompt_variant)
        if key not in done:
            todo.append((sample_idx, r))
    if not todo:
        logger.info("[%s | %s] nothing to do", task, judge)
        return
    logger.info(
        "[%s | %s] starting cell | pending=%d | total_sample=%d | output=%s",
        task,
        judge,
        len(todo),
        len(sample_df),
        raw_jsonl.name,
    )

    t0 = time.time()
    buf: list[dict[str, Any]] = []
    total_todo = len(todo)

    def _work(payload: tuple[int, pd.Series]) -> dict[str, Any]:
        sample_idx, r = payload
        claim_id = str(r["claim_id"])
        try:
            if task == "claim_ambiguity":
                score, level, details = _judge_claim_native(r, model=judge, base_url=base_url)
            elif task == "evidence_ambiguity":
                score, level, details = _judge_evidence_native(r, model=judge, base_url=base_url)
            elif task == "grounding_ambiguity":
                score, level, details = _judge_grounding_native(
                    r, model=judge, base_url=base_url, proxy_output_from_sample=proxy_output_from_sample
                )
            elif task == "reasoning_ambiguity":
                score, level, details = _judge_reasoning_native(
                    r, model=judge, base_url=base_url, proxy_output_from_sample=proxy_output_from_sample
                )
            else:
                raise ValueError(f"Unknown task: {task}")
            return {
                "claim_id": claim_id,
                "sample_idx": sample_idx,
                "task": task,
                "judge": judge,
                "prompt_variant": "pipeline_native",
                "ambiguity_score": float(score),
                "level": level,
                "details_json": json.dumps(details, ensure_ascii=False),
                "error": None,
            }
        except Exception as e:  # noqa: BLE001
            return {
                "claim_id": claim_id,
                "sample_idx": sample_idx,
                "task": task,
                "judge": judge,
                "prompt_variant": "pipeline_native",
                "ambiguity_score": None,
                "level": None,
                "details_json": None,
                "error": f"{type(e).__name__}: {e}",
            }

    with ThreadPoolExecutor(max_workers=jobs) as ex:
        futures = [ex.submit(_work, payload) for payload in todo]
        n_done = 0
        for fut in as_completed(futures):
            row = fut.result()
            buf.append(row)
            n_done += 1
            if len(buf) >= save_every:
                append_rows(raw_jsonl, buf)
                buf = []
            elapsed_s = time.time() - t0
            per_item_s = elapsed_s / n_done if n_done else 0.0
            eta_s = per_item_s * (total_todo - n_done)
            if n_done % 10 == 0 or n_done == total_todo:
                logger.info(
                    "[%s | %s] %d/%d done | elapsed=%.1fs | eta=%.1fs | last_sample=%d/%d | claim_id=%s",
                    task,
                    judge,
                    n_done,
                    total_todo,
                    elapsed_s,
                    eta_s,
                    int(row.get("sample_idx", -1)),
                    len(sample_df),
                    str(row.get("claim_id", "")),
                )
    append_rows(raw_jsonl, buf)


def main() -> None:
    global JUDGE_CONFIGS
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample-csv", default=str(DEFAULT_SAMPLE))
    parser.add_argument("--out-dir", default=str(DEFAULT_OUT))
    parser.add_argument("--tasks", nargs="+", choices=TASKS, default=TASKS)
    parser.add_argument("--ollama-judges", nargs="+", default=DEFAULT_OLLAMA_JUDGES)
    parser.add_argument("--openai-judges", nargs="+", default=DEFAULT_OPENAI_JUDGES)
    parser.add_argument("--jobs-local", type=int, default=4)
    parser.add_argument("--save-every", type=int, default=20)
    parser.add_argument(
        "--proxy-output-from-sample",
        action="store_true",
        help="When analysis_text/veracity_score are missing, proxy with context+veracity_label for grounding/reasoning tasks.",
    )
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO, format="%(asctime)s %(levelname)s: %(message)s")
    load_dotenv(REPO / "env", override=False)
    load_dotenv(REPO / ".env", override=False)

    sample_csv = Path(args.sample_csv)
    out_dir = Path(args.out_dir)
    if not sample_csv.exists():
        raise SystemExit(f"Missing sample CSV: {sample_csv}")
    sample_df = pd.read_csv(sample_csv)
    if "claim_id" not in sample_df.columns:
        raise SystemExit(f"{sample_csv} must include claim_id")

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "sample_100.csv").write_text(sample_csv.read_text(encoding="utf-8"), encoding="utf-8")

    base_url = os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434")
    judges_ollama = [j.strip() for j in args.ollama_judges if str(j).strip()]
    judges_openai = [j.strip() for j in args.openai_judges if str(j).strip()]
    judges: list[str] = []
    seen: set[str] = set()
    for j in judges_ollama + judges_openai:
        if j not in seen:
            judges.append(j)
            seen.add(j)
    if not judges:
        raise SystemExit("No judges selected. Pass --ollama-judges and/or --openai-judges.")
    JUDGE_CONFIGS = {
        **{name: {"kind": "ollama", "base_url": base_url} for name in judges_ollama},
        **{name: {"kind": "openai"} for name in judges_openai},
    }
    if judges_openai and not os.environ.get("OPENAI_API_KEY"):
        raise SystemExit("OPENAI_API_KEY is required when using --openai-judges.")

    logger.info("Using sample: %s", sample_csv)
    logger.info("Writing to: %s", out_dir)
    logger.info("Judges (all): %s", ", ".join(judges))
    if judges_ollama:
        logger.info("Ollama judges: %s", ", ".join(judges_ollama))
    if judges_openai:
        logger.info("OpenAI judges: %s", ", ".join(judges_openai))

    total_cells = len(judges) * len(args.tasks)
    cell_idx = 0
    for judge in judges:
        judge_file = out_dir / f"raw_judgments__{_safe_name(judge)}.jsonl"
        logger.info("Judge %s output file: %s", judge, judge_file)
        for task in args.tasks:
            cell_idx += 1
            logger.info(
                "[cell %d/%d] model=%s task=%s start_time=%s",
                cell_idx,
                total_cells,
                judge,
                task,
                time.strftime("%Y-%m-%d %H:%M:%S"),
            )
            run_cell(
                sample_df,
                task=task,
                judge=judge,
                base_url=base_url,
                raw_jsonl=judge_file,
                jobs=args.jobs_local,
                save_every=args.save_every,
                proxy_output_from_sample=bool(args.proxy_output_from_sample),
            )

    logger.info("Done. Per-judge raw judgments are under: %s", out_dir)


if __name__ == "__main__":
    main()
