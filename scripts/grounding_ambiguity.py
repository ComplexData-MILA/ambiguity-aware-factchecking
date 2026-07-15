"""Run output grounding ambiguity scorers on FEVER evidence CSV.

Input:  data/fever_claims_slice_300_scores_evidence.csv
Output: data/fever_claims_slice_300_grounding_ambiguity.csv

Scores:
- false_attribution: phantom citation rate from false_attribution.py
- instruction_ambiguity: Phi_ti from instruction_ambuguity.py (0 compliant, 1 non-compliant)
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import socket
import sys
import time
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

try:
    csv.field_size_limit(sys.maxsize)
except OverflowError:
    csv.field_size_limit(2**31 - 1)


_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))


from src.output_layer.grounding.false_attribution import audit_phantom_citations_with_ollama  # noqa: E402
from src.output_layer.grounding.instruction_ambuguity import (  # noqa: E402
    judge_task_instruction_ambiguity_with_ollama,
)


PROTOCOL = (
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

FIELDNAMES = [
    "claim",
    "evidence",
    "analysis",
    "false_attribution",
    "instruction_ambiguity",
    "n_citations",
    "phantom_count",
    "false_attribution_error",
    "instruction_ambiguity_error",
]


def _parse_evidence_map(raw: str) -> dict[str, str]:
    s = (raw or "").strip()
    if not s:
        return {}
    try:
        obj = json.loads(s)
    except json.JSONDecodeError:
        try:
            obj = json.loads(s.replace('""', '"'))
        except Exception:
            return {}
    if not isinstance(obj, dict):
        return {}
    return {str(k): "" if v is None else str(v) for k, v in obj.items()}


def _can_reach_ollama(base_url: str) -> bool:
    try:
        u = urlparse(base_url)
        host = u.hostname
        port = u.port or (443 if u.scheme == "https" else 80)
        if not host:
            return False
        with socket.create_connection((host, port), timeout=0.4):
            return True
    except OSError:
        return False


def _claim_preview(claim: str, max_len: int = 80) -> str:
    text = claim.replace("\n", " ").strip()
    if len(text) <= max_len:
        return text
    return text[: max_len - 3] + "..."


def _protocol_score(raw_score: str) -> int:
    """Convert the CSV score to the protocol's 0-100 integer scale."""

    try:
        score = float(str(raw_score).strip())
    except ValueError:
        return 0
    if 0.0 <= score <= 1.0:
        score *= 100.0
    return max(0, min(100, int(round(score))))


def _system_output_from_row(row: dict[str, str]) -> str:
    """Reconstruct the JSON output required by the protocol from parsed CSV fields."""

    return json.dumps(
        {
            "veracity_score": _protocol_score(str(row.get("veracity_score", ""))),
            "analysis": str(row.get("analysis_text") or ""),
        },
        ensure_ascii=False,
    )


def _load_existing_rows(output_path: Path) -> dict[str, dict[str, str]]:
    if not output_path.exists():
        return {}
    with output_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        rows: dict[str, dict[str, str]] = {}
        for row in reader:
            claim = str(row.get("claim") or "")
            if claim:
                rows[claim] = row
        return rows


def _is_complete_existing_row(row: dict[str, str] | None) -> bool:
    if row is None:
        return False
    false_attr = str(row.get("false_attribution") or "").strip()
    instruction = str(row.get("instruction_ambiguity") or "").strip()
    if not false_attr or false_attr == "unknown":
        return False
    if not instruction or instruction == "unknown":
        return False
    if str(row.get("false_attribution_error") or "").strip():
        return False
    if str(row.get("instruction_ambiguity_error") or "").strip():
        return False
    try:
        float(false_attr)
        int(instruction)
        int(str(row.get("n_citations") or "").strip())
        int(str(row.get("phantom_count") or "").strip())
    except ValueError:
        return False
    return True


def _call_with_retries(
    fn: Any,
    *,
    label: str,
    progress_prefix: str,
    attempts: int,
    retry_sleep_s: float,
) -> Any:
    last_error: Exception | None = None
    for attempt in range(1, attempts + 1):
        try:
            return fn()
        except Exception as exc:  # noqa: BLE001 - batch retry wrapper
            last_error = exc
            if attempt >= attempts:
                raise
            print(
                f"{progress_prefix} {label} attempt {attempt}/{attempts} failed: "
                f"{type(exc).__name__}: {exc} | retrying in {retry_sleep_s:.1f}s",
                flush=True,
            )
            time.sleep(retry_sleep_s)
    if last_error is not None:
        raise last_error
    raise RuntimeError(f"{label} retry wrapper exited unexpectedly")


def run(
    *,
    input_path: Path,
    output_path: Path,
    ollama_model: str,
    ollama_base_url: str,
    timeout_s: float,
    log_every: int,
    resume: bool,
    attempts: int,
    retry_sleep_s: float,
    save_every: int,
) -> None:
    if not _can_reach_ollama(ollama_base_url):
        raise SystemExit(
            "Ollama is not reachable. Start Ollama (default http://localhost:11434) "
            "or pass --ollama-base-url to point at a running server."
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    existing_rows = _load_existing_rows(output_path) if resume else {}
    reused = 0
    recomputed = 0

    with input_path.open("r", encoding="utf-8", newline="") as f_in, output_path.open(
        "w", encoding="utf-8", newline=""
    ) as f_out:
        rows = list(csv.DictReader(f_in))
        total = len(rows)
        writer = csv.DictWriter(f_out, fieldnames=FIELDNAMES, extrasaction="ignore")
        writer.writeheader()
        f_out.flush()
        os.fsync(f_out.fileno())

        print(
            f"Starting grounding ambiguity scoring: {total} rows | "
            f"Ollama model={ollama_model} | output={output_path}",
            flush=True,
        )
        if resume and existing_rows:
            print(
                f"Resume enabled: loaded {len(existing_rows)} existing grounding row(s) from {output_path}",
                flush=True,
            )

        for i, row in enumerate(rows, start=1):
            claim = str(row.get("claim_text") or row.get("claim") or "")
            evidence_raw = str(row.get("evidence") or "")
            analysis = str(row.get("analysis_text") or "")
            system_output = _system_output_from_row(row)
            progress_prefix = f"[{i}/{total}]"

            existing = existing_rows.get(claim) if resume else None
            if _is_complete_existing_row(existing):
                writer.writerow({field: existing.get(field, "") for field in FIELDNAMES})
                reused += 1
                if i % save_every == 0 or i == total:
                    f_out.flush()
                    os.fsync(f_out.fileno())
                pct_done = 100.0 * i / total if total else 100.0
                if i % log_every == 0 or i == total:
                    print(
                        f"[{i}/{total}] {pct_done:.1f}% done | reused existing grounding row",
                        flush=True,
                    )
                continue

            ev_map = _parse_evidence_map(evidence_raw)
            evidence = [{"id": url, "text": text} for url, text in ev_map.items()]
            recomputed += 1

            pct = 100.0 * (i - 1) / total if total else 0.0
            print(
                f"[{i}/{total}] {pct:.1f}% - grounding {len(evidence)} evidence item(s): "
                f"{_claim_preview(claim)}",
                flush=True,
            )

            false_attribution_value: str | float = "unknown"
            n_citations: str | int = ""
            phantom_count: str | int = ""
            false_attribution_error = ""
            try:
                false_attr = _call_with_retries(
                    lambda: audit_phantom_citations_with_ollama(
                        evidence=evidence,
                        model_output=analysis,
                        model_reasoning=None,
                        extract_if_missing=True,
                        ollama_base_url=ollama_base_url,
                        ollama_model=ollama_model,
                        timeout_s=timeout_s,
                        sleep_s=0.0,
                    ),
                    label="false_attribution",
                    progress_prefix=progress_prefix,
                    attempts=attempts,
                    retry_sleep_s=retry_sleep_s,
                )
                false_attribution_value = float(false_attr.get("phi_fa", 0.0))
                n_citations = int(false_attr.get("n_citations", 0))
                phantom_count = int(false_attr.get("phantom_count", 0))
            except Exception as e:  # noqa: BLE001 - keep batch jobs moving on slow/invalid Ollama responses
                false_attribution_error = f"{type(e).__name__}: {e}"
                print(f"[{i}/{total}] false_attribution failed: {false_attribution_error}", flush=True)

            instruction_ambiguity_value: str | int = "unknown"
            instruction_ambiguity_error = ""
            try:
                instruction = _call_with_retries(
                    lambda: judge_task_instruction_ambiguity_with_ollama(
                        system_output=system_output,
                        protocol=PROTOCOL,
                        required_fields=("veracity_score", "analysis"),
                        allowed_verdict_labels=tuple(str(x) for x in range(101)),
                        ollama_base_url=ollama_base_url,
                        ollama_model=ollama_model,
                        timeout_s=timeout_s,
                    ),
                    label="instruction_ambiguity",
                    progress_prefix=progress_prefix,
                    attempts=attempts,
                    retry_sleep_s=retry_sleep_s,
                )
                instruction_ambiguity_value = int(instruction.get("phi_ti", 0))
            except Exception as e:  # noqa: BLE001 - keep batch jobs moving on slow/invalid Ollama responses
                instruction_ambiguity_error = f"{type(e).__name__}: {e}"
                print(f"[{i}/{total}] instruction_ambiguity failed: {instruction_ambiguity_error}", flush=True)

            writer.writerow(
                {
                    "claim": claim,
                    "evidence": evidence_raw,
                    "analysis": analysis,
                    "false_attribution": false_attribution_value,
                    "instruction_ambiguity": instruction_ambiguity_value,
                    "n_citations": n_citations,
                    "phantom_count": phantom_count,
                    "false_attribution_error": false_attribution_error,
                    "instruction_ambiguity_error": instruction_ambiguity_error,
                }
            )
            if i % save_every == 0 or i == total:
                f_out.flush()
                os.fsync(f_out.fileno())

            pct_done = 100.0 * i / total if total else 100.0
            if i % log_every == 0 or i == total:
                print(
                    f"[{i}/{total}] {pct_done:.1f}% done | "
                    f"false_attribution={false_attribution_value} "
                    f"instruction_ambiguity={instruction_ambiguity_value} "
                    f"citations={n_citations or 'unknown'}",
                    flush=True,
                )

        print(
            f"Grounding ambiguity scoring complete: reused={reused} recomputed={recomputed}",
            flush=True,
        )


def main() -> None:
    default_input = _REPO_ROOT / "data" / "fever_claims_slice_300_scores_evidence.csv"
    default_output = _REPO_ROOT / "data" / "fever_claims_slice_300_grounding_ambiguity.csv"

    parser = argparse.ArgumentParser(
        description="Score false attribution and instruction ambiguity from FEVER evidence CSV."
    )
    parser.add_argument("--input", type=Path, default=default_input, help="Input CSV path.")
    parser.add_argument("--output", type=Path, default=default_output, help="Output CSV path.")
    parser.add_argument(
        "--ollama-model",
        type=str,
        default=os.environ.get("OLLAMA_MODEL", "llama3.1:8b"),
        help="Ollama model for grounding judges.",
    )
    parser.add_argument(
        "--ollama-base-url",
        type=str,
        default=os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434"),
        help="Ollama base URL.",
    )
    parser.add_argument(
        "--log-every",
        type=int,
        default=1,
        metavar="N",
        help="Print completion summary every N rows (default: 1).",
    )
    parser.add_argument(
        "--timeout-s",
        type=float,
        default=120.0,
        help="Timeout in seconds for each Ollama judge call (default: 120).",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Reuse complete rows from an existing output file and recompute only missing/error rows.",
    )
    parser.add_argument(
        "--attempts",
        type=int,
        default=3,
        help="Maximum retry attempts for each Ollama-backed judge call (default: 3).",
    )
    parser.add_argument(
        "--retry-sleep",
        type=float,
        default=2.0,
        help="Seconds to wait between retry attempts (default: 2.0).",
    )
    parser.add_argument(
        "--save-every",
        type=int,
        default=10,
        help="Flush output to disk every N rows so partial progress is resumable (default: 10).",
    )
    args = parser.parse_args()

    inp = args.input if args.input.is_absolute() else _REPO_ROOT / args.input
    out = args.output if args.output.is_absolute() else _REPO_ROOT / args.output

    if not inp.exists():
        raise SystemExit(f"Input not found: {inp}")
    if args.log_every < 1:
        raise SystemExit("--log-every must be >= 1")
    if args.attempts < 1:
        raise SystemExit("--attempts must be >= 1")
    if args.retry_sleep < 0:
        raise SystemExit("--retry-sleep must be >= 0")
    if args.save_every < 1:
        raise SystemExit("--save-every must be >= 1")

    run(
        input_path=inp,
        output_path=out,
        ollama_model=str(args.ollama_model),
        ollama_base_url=str(args.ollama_base_url).rstrip("/"),
        timeout_s=float(args.timeout_s),
        log_every=int(args.log_every),
        resume=bool(args.resume),
        attempts=int(args.attempts),
        retry_sleep_s=float(args.retry_sleep),
        save_every=int(args.save_every),
    )
    print(f"Wrote: {out.resolve()}")


if __name__ == "__main__":
    main()
