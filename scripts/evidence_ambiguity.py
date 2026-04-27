"""Score evidence ambiguity for FEVER slice CSV.

Input:  data/fever_claims_slice_300_scores_evidence.csv
Output: CSV with columns:
  - claim
  - evidence
  - evidence_contradiction
  - evidence_gaps
  - evidence_timlines

"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys
from datetime import date
from pathlib import Path
from typing import Any


_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))


from src.input_layer.evidence.evidence_contradiction import (  # noqa: E402
    compute_evidence_contradiction_with_ollama,
)
from src.input_layer.evidence.evidence_gaps import compute_evidence_gap_from_items  # noqa: E402
from src.input_layer.evidence.evidence_timeliness import compute_evidence_timeliness  # noqa: E402


def _claim_preview(claim: str, max_len: int = 80) -> str:
    text = claim.replace("\n", " ").strip()
    if len(text) <= max_len:
        return text
    return text[: max_len - 3] + "..."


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
    out: dict[str, str] = {}
    for k, v in obj.items():
        out[str(k)] = "" if v is None else str(v)
    return out


_RE_ISO_DATE = re.compile(r"\b(20\d{2})-(\d{2})-(\d{2})\b")
_RE_YEAR = re.compile(r"\b(19\d{2}|20\d{2})\b")


def _extract_evidence_date(text: str) -> date | None:
    if not text:
        return None
    m = _RE_ISO_DATE.search(text)
    if m:
        try:
            return date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
        except ValueError:
            return None
    y = _RE_YEAR.search(text)
    if y:
        try:
            return date(int(y.group(1)), 1, 1)
        except ValueError:
            return None
    return None


def _can_reach_ollama(base_url: str) -> bool:
    # Fast reachability probe that avoids long HTTP timeouts on some Windows setups.
    import socket
    from urllib.parse import urlparse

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


def run(
    *,
    input_path: Path,
    output_path: Path,
    ollama_model: str,
    ollama_base_url: str,
    log_every: int,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if not _can_reach_ollama(ollama_base_url):
        raise SystemExit(
            "Ollama is not reachable. Start Ollama (default http://localhost:11434) "
            "or pass --ollama-base-url to point at a running server."
        )

    query_date = date.today()

    with input_path.open("r", encoding="utf-8", newline="") as f_in, output_path.open(
        "w", encoding="utf-8", newline=""
    ) as f_out:
        rows = list(csv.DictReader(f_in))
        total = len(rows)
        print(
            f"Starting evidence ambiguity scoring: {total} rows | "
            f"Ollama model={ollama_model} | output={output_path}",
            flush=True,
        )

        fieldnames = ["claim", "evidence", "evidence_contradiction", "evidence_gaps", "evidence_timlines"]
        writer = csv.DictWriter(f_out, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()

        for i, row in enumerate(rows, start=1):
            claim = str(row.get("claim_text") or row.get("claim") or "")
            evidence_raw = str(row.get("evidence") or "")

            ev_map = _parse_evidence_map(evidence_raw)
            ev_items = [{"id": url, "text": txt} for url, txt in ev_map.items()]
            pct = 100.0 * (i - 1) / total if total else 0.0
            print(
                f"[{i}/{total}] {pct:.1f}% - scoring {len(ev_items)} evidence item(s): "
                f"{_claim_preview(claim)}",
                flush=True,
            )

            # evidence_gaps
            gaps = compute_evidence_gap_from_items(ev_items)
            evidence_gaps = str(gaps.get("gap_category") or "")

            # evidence_contradiction (requires labels; we label with Ollama)
            out = compute_evidence_contradiction_with_ollama(
                claim=claim,
                evidence=ev_items,
                ollama_base_url=ollama_base_url,
                ollama_model=ollama_model,
                timeout_s=60.0,
                sleep_s=0.0,
            )
            score = out.get("evidence_contradiction_score")
            evidence_contradiction_val = "" if score is None else str(float(score))

            # evidence_timeliness (heuristically extract evidence dates)
            dated: list[dict[str, Any]] = []
            for it in ev_items:
                d = _extract_evidence_date(str(it.get("text", "")))
                if d is not None:
                    dated.append({"id": str(it.get("id", "")), "text": str(it.get("text", "")), "evidence_date": d})

            evidence_timlines_val: str
            if not dated:
                evidence_timlines_val = "unknown"
            else:
                t = compute_evidence_timeliness(
                    {
                        "claim": claim,
                        "query_date": query_date,
                        "evidence": dated,
                    }
                )
                evidence_timlines_val = str(t.get("ambiguity_level") or "unknown")

            writer.writerow(
                {
                    "claim": claim,
                    "evidence": evidence_raw,
                    "evidence_contradiction": evidence_contradiction_val,
                    "evidence_gaps": evidence_gaps,
                    "evidence_timlines": evidence_timlines_val,
                }
            )
            pct_done = 100.0 * i / total if total else 100.0
            if i % log_every == 0 or i == total:
                print(
                    f"[{i}/{total}] {pct_done:.1f}% done | "
                    f"contradiction={evidence_contradiction_val or 'unknown'} "
                    f"gaps={evidence_gaps} timelines={evidence_timlines_val}",
                    flush=True,
                )


def main() -> None:
    default_input = _REPO_ROOT / "data" / "fever_claims_slice_300_scores_evidence.csv"
    default_output = _REPO_ROOT / "data" / "fever_claims_slice_300_evidence_ambiguity.csv"

    parser = argparse.ArgumentParser(
        description="Score evidence ambiguity (contradiction, gaps, timeliness) from FEVER evidence CSV."
    )
    parser.add_argument("--input", type=Path, default=default_input, help="Input CSV path.")
    parser.add_argument("--output", type=Path, default=default_output, help="Output CSV path.")
    parser.add_argument(
        "--ollama-model",
        type=str,
        default=os.environ.get("OLLAMA_MODEL", "llama3.1:8b"),
        help="Ollama model for contradiction labeling.",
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

