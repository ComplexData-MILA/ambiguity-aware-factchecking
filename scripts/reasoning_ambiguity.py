"""Run output reasoning ambiguity scorers on FEVER evidence CSV.

Input:  data/fever_claims_slice_300_scores_evidence.csv
Output: data/fever_claims_slice_300_reasoning_ambiguity.csv

Scores:
- ambiguity_awareness_failure: 1 if the output does not abstain, else 0
- evidence_reasoning_failure: Phi_er from evidence_reasoning_failure.py
- internal_contradiction: Phi_ic from internal_contradiction.py
- temporal_reasoning_failure: Phi_tr from temporal_reasonoing_failure.py
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import socket
import sys
from pathlib import Path
from urllib.parse import urlparse


_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))


from src.output_layer.reasoning.ambuguity_awarness_failure import judge_abstention_with_ollama  # noqa: E402
from src.output_layer.reasoning.evidence_reasoning_failure import (  # noqa: E402
    judge_evidence_reasoning_failure_with_ollama,
)
from src.output_layer.reasoning.internal_contradiction import judge_internal_contradiction_with_ollama  # noqa: E402
from src.output_layer.reasoning.temporal_reasonoing_failure import (  # noqa: E402
    judge_temporal_reasoning_failure_with_ollama,
)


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


def run(
    *,
    input_path: Path,
    output_path: Path,
    ollama_model: str,
    ollama_base_url: str,
    log_every: int,
) -> None:
    if not _can_reach_ollama(ollama_base_url):
        raise SystemExit(
            "Ollama is not reachable. Start Ollama (default http://localhost:11434) "
            "or pass --ollama-base-url to point at a running server."
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)

    with input_path.open("r", encoding="utf-8", newline="") as f_in, output_path.open(
        "w", encoding="utf-8", newline=""
    ) as f_out:
        rows = list(csv.DictReader(f_in))
        total = len(rows)

        fieldnames = [
            "claim",
            "veracity_score",
            "analysis",
            "evidence",
            "ambiguity_awareness_failure",
            "evidence_reasoning_failure",
            "internal_contradiction",
            "temporal_reasoning_failure",
        ]
        writer = csv.DictWriter(f_out, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()

        print(
            f"Starting reasoning ambiguity scoring: {total} rows | "
            f"Ollama model={ollama_model} | output={output_path}",
            flush=True,
        )

        for i, row in enumerate(rows, start=1):
            claim = str(row.get("claim_text") or row.get("claim") or "")
            veracity_score = str(row.get("veracity_score") or "")
            analysis = str(row.get("analysis_text") or "")
            evidence_raw = str(row.get("evidence") or "")

            ev_map = _parse_evidence_map(evidence_raw)
            evidence = [{"id": url, "text": text} for url, text in ev_map.items()]

            pct = 100.0 * (i - 1) / total if total else 0.0
            print(
                f"[{i}/{total}] {pct:.1f}% - reasoning over {len(evidence)} evidence item(s): "
                f"{_claim_preview(claim)}",
                flush=True,
            )

            abstention = judge_abstention_with_ollama(
                claim=claim,
                system_output=analysis,
                ollama_base_url=ollama_base_url,
                ollama_model=ollama_model,
                timeout_s=60.0,
            )
            ambiguity_awareness_failure = 1 - int(abstention.get("alpha", 0))

            evidence_reasoning = judge_evidence_reasoning_failure_with_ollama(
                reasoning=analysis,
                evidence=evidence,
                ollama_base_url=ollama_base_url,
                ollama_model=ollama_model,
                timeout_s=60.0,
            )

            internal = judge_internal_contradiction_with_ollama(
                reasoning=analysis,
                verdict_label=veracity_score,
                ollama_base_url=ollama_base_url,
                ollama_model=ollama_model,
                timeout_s=60.0,
            )

            temporal = judge_temporal_reasoning_failure_with_ollama(
                claim=claim,
                reasoning=analysis,
                evidence=evidence,
                ollama_base_url=ollama_base_url,
                ollama_model=ollama_model,
                timeout_s=60.0,
            )

            evidence_reasoning_failure = int(evidence_reasoning.get("phi_er", 0))
            internal_contradiction = int(internal.get("phi_ic", 0))
            temporal_reasoning_failure = int(temporal.get("phi_tr", 0))

            writer.writerow(
                {
                    "claim": claim,
                    "veracity_score": veracity_score,
                    "analysis": analysis,
                    "evidence": evidence_raw,
                    "ambiguity_awareness_failure": ambiguity_awareness_failure,
                    "evidence_reasoning_failure": evidence_reasoning_failure,
                    "internal_contradiction": internal_contradiction,
                    "temporal_reasoning_failure": temporal_reasoning_failure,
                }
            )

            pct_done = 100.0 * i / total if total else 100.0
            if i % log_every == 0 or i == total:
                print(
                    f"[{i}/{total}] {pct_done:.1f}% done | "
                    f"amb_awareness={ambiguity_awareness_failure} "
                    f"evidence_reasoning={evidence_reasoning_failure} "
                    f"internal={internal_contradiction} "
                    f"temporal={temporal_reasoning_failure}",
                    flush=True,
                )


def main() -> None:
    default_input = _REPO_ROOT / "data" / "fever_claims_slice_300_scores_evidence.csv"
    default_output = _REPO_ROOT / "data" / "fever_claims_slice_300_reasoning_ambiguity.csv"

    parser = argparse.ArgumentParser(
        description="Score output reasoning ambiguity from FEVER evidence CSV."
    )
    parser.add_argument("--input", type=Path, default=default_input, help="Input CSV path.")
    parser.add_argument("--output", type=Path, default=default_output, help="Output CSV path.")
    parser.add_argument(
        "--ollama-model",
        type=str,
        default=os.environ.get("OLLAMA_MODEL", "llama3.1:8b"),
        help="Ollama model for reasoning judges.",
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
    args = parser.parse_args()

    inp = args.input if args.input.is_absolute() else _REPO_ROOT / args.input
    out = args.output if args.output.is_absolute() else _REPO_ROOT / args.output

    if not inp.exists():
        raise SystemExit(f"Input not found: {inp}")
    if args.log_every < 1:
        raise SystemExit("--log-every must be >= 1")

    run(
        input_path=inp,
        output_path=out,
        ollama_model=str(args.ollama_model),
        ollama_base_url=str(args.ollama_base_url).rstrip("/"),
        log_every=int(args.log_every),
    )
    print(f"Wrote: {out.resolve()}")


if __name__ == "__main__":
    main()

