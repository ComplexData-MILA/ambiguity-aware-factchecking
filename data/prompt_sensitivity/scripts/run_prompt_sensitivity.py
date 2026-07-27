"""Run the prompt-sensitivity sweep for one, several, or all ambiguity judges.

For each selected metric, scores every claim in ``sample_100.csv`` under that
metric's ``PROMPT_VARIANTS`` — see ``metrics/<name>.py`` for each metric's
variant texts and count (originally 4 variants per metric, pruned per-metric
to whichever number is best-agreeing per Fleiss' kappa/ICC(2,1) -- most
metrics kept 3, ``instruction_ambiguity`` kept 2 -- see
data/prompt_sensitivity/RESULTS.md). Model is fixed at ``llama3.1:8b`` (or
``--ollama-model``); only the judge instruction wording changes between
variants, everything else (evidence, veracity_score, analysis_text) is reused
as-is from the existing veracity run.

Output: one CSV per metric at ``data/prompt_sensitivity/<type>/<metric>.csv``,
with one row per (claim, variant) — i.e. ``n_claims * len(PROMPT_VARIANTS)``
rows per metric.

Usage:
    python3 run_prompt_sensitivity.py --metric false_attribution --limit 5
    python3 run_prompt_sensitivity.py --metric all --resume
"""

from __future__ import annotations

import argparse
import csv
import os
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

from ollama_common import OLLAMA_MODEL, can_reach_ollama, parse_evidence_json  # noqa: E402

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

DEFAULT_INPUT = _REPO_ROOT / "sample_100.csv"


def _output_path(module: Any) -> Path:
    return _PROMPT_SENSITIVITY_DIR / module.AMBIGUITY_TYPE / f"{module.METRIC_NAME}.csv"


def _fieldnames(module: Any) -> list[str]:
    return ["claim_id", "claim", "variant", *module.RESULT_FIELDS, "raw", "error"]


def _load_existing_keys(output_path: Path) -> set[tuple[str, str]]:
    if not output_path.exists():
        return set()
    keys: set[tuple[str, str]] = set()
    with output_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            claim_id = str(row.get("claim_id") or "")
            variant = str(row.get("variant") or "")
            if claim_id and variant and not str(row.get("error") or "").strip():
                keys.add((claim_id, variant))
    return keys


def _load_rows(input_path: Path, limit: int | None) -> list[dict[str, str]]:
    with input_path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if limit is not None:
        rows = rows[:limit]
    return rows


def _claim_preview(claim: str, max_len: int = 70) -> str:
    text = claim.replace("\n", " ").strip()
    return text if len(text) <= max_len else text[: max_len - 3] + "..."


def run_metric(
    module: Any,
    rows: list[dict[str, str]],
    *,
    model: str,
    base_url: str,
    timeout_s: float,
    attempts: int,
    retry_sleep_s: float,
    resume: bool,
    save_every: int,
    log_every: int,
) -> None:
    output_path = _output_path(module)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = _fieldnames(module)
    n_variants = len(module.PROMPT_VARIANTS)

    existing_keys = _load_existing_keys(output_path) if resume else set()
    mode = "a" if (resume and output_path.exists()) else "w"
    write_header = mode == "w"

    total_calls = len(rows) * n_variants
    done = 0
    print(
        f"=== {module.METRIC_NAME} ({module.AMBIGUITY_TYPE}) === "
        f"{len(rows)} claims x {n_variants} variants = {total_calls} calls | "
        f"model={model} | output={output_path}",
        flush=True,
    )
    if resume and existing_keys:
        print(f"Resume enabled: {len(existing_keys)} (claim,variant) pairs already complete.", flush=True)

    with output_path.open(mode, encoding="utf-8", newline="") as f_out:
        writer = csv.DictWriter(f_out, fieldnames=fieldnames, extrasaction="ignore")
        if write_header:
            writer.writeheader()

        for row in rows:
            claim_id = str(row.get("claim_id") or "")
            claim = str(row.get("claim") or "")
            evidence = parse_evidence_json(str(row.get("evidence_json") or ""))
            cache: dict[str, Any] = {}

            for variant_idx in range(n_variants):
                variant = str(variant_idx + 1)
                done += 1
                if (claim_id, variant) in existing_keys:
                    continue

                result = module.run_variant(
                    row,
                    evidence,
                    variant_idx,
                    model=model,
                    base_url=base_url,
                    timeout_s=timeout_s,
                    attempts=attempts,
                    retry_sleep_s=retry_sleep_s,
                    cache=cache,
                )
                out_row = {"claim_id": claim_id, "claim": claim, "variant": variant, **result}
                writer.writerow(out_row)

                if done % save_every == 0 or done == total_calls:
                    f_out.flush()
                    os.fsync(f_out.fileno())
                if done % log_every == 0 or done == total_calls:
                    pct = 100.0 * done / total_calls if total_calls else 100.0
                    err = result.get("error") or ""
                    status = f"error={err}" if err else "ok"
                    print(
                        f"[{done}/{total_calls}] {pct:.1f}% variant={variant} {status} "
                        f"| {_claim_preview(claim)}",
                        flush=True,
                    )

    print(f"Wrote: {output_path.resolve()}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the ambiguity-judge prompt-sensitivity sweep.")
    parser.add_argument(
        "--metric",
        action="append",
        choices=[*METRIC_MODULES.keys(), "all"],
        help="Metric(s) to run. Repeat for multiple, or pass 'all'. Default: all.",
    )
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT, help="Input CSV path (default: sample_100.csv).")
    parser.add_argument("--limit", type=int, default=None, help="Only process the first N claims (for dry runs).")
    parser.add_argument("--ollama-model", type=str, default=os.environ.get("OLLAMA_MODEL", OLLAMA_MODEL))
    parser.add_argument("--ollama-base-url", type=str, default=os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434"))
    parser.add_argument("--timeout-s", type=float, default=120.0)
    parser.add_argument("--attempts", type=int, default=3)
    parser.add_argument("--retry-sleep", type=float, default=2.0)
    parser.add_argument("--save-every", type=int, default=10)
    parser.add_argument("--log-every", type=int, default=1)
    parser.add_argument("--resume", action="store_true", help="Skip (claim,variant) pairs already in the output CSV.")
    args = parser.parse_args()

    if not args.input.exists():
        raise SystemExit(f"Input not found: {args.input}")

    metrics = args.metric or ["all"]
    if "all" in metrics:
        selected = list(METRIC_MODULES.keys())
    else:
        selected = list(dict.fromkeys(metrics))

    if not can_reach_ollama(args.ollama_base_url):
        raise SystemExit(
            f"Ollama is not reachable at {args.ollama_base_url}. Start it first "
            "(and ensure llama3.1:8b is pulled)."
        )

    rows = _load_rows(args.input, args.limit)
    print(f"Loaded {len(rows)} claims from {args.input}", flush=True)

    t0 = time.time()
    for name in selected:
        run_metric(
            METRIC_MODULES[name],
            rows,
            model=str(args.ollama_model),
            base_url=str(args.ollama_base_url).rstrip("/"),
            timeout_s=float(args.timeout_s),
            attempts=int(args.attempts),
            retry_sleep_s=float(args.retry_sleep),
            resume=bool(args.resume),
            save_every=int(args.save_every),
            log_every=int(args.log_every),
        )
    elapsed = time.time() - t0
    print(f"Done: {len(selected)} metric(s) in {elapsed:.1f}s", flush=True)


if __name__ == "__main__":
    main()
