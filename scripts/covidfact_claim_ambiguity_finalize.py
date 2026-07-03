from __future__ import annotations

import csv
import json
import math
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
CSV_PATH = REPO_ROOT / "data" / "experiments" / "covidfact" / "claim_ambiguity_full.csv"
INVALID_PATH = REPO_ROOT / "data" / "experiments" / "covidfact" / "claim_ambiguity_full_invalid_claims.jsonl"
STATUS_PATH = REPO_ROOT / "data" / "experiments" / "covidfact" / "claim_ambiguity_full_status.json"
REPAIR_LOG_PATH = Path("/tmp/covidfact_claim_ambiguity_repair.log")


def _remaining_invalid_rows(path: Path) -> int:
    if not path.exists():
        return 0
    with path.open(encoding="utf-8") as f:
        return sum(1 for line in f if line.strip())


def _validate_final_csv(path: Path) -> int:
    required = [
        "claim",
        "veracity",
        "polysemy",
        "vagueness",
        "temporal_underspecification",
        "geo_underspecification",
        "label",
        "dataset",
        "split",
    ]
    with path.open(encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        fieldnames = reader.fieldnames or []
        rows = list(reader)

    if fieldnames != required:
        raise SystemExit(f"Unexpected fieldnames: {fieldnames}")
    if len(rows) != 3920:
        raise SystemExit(f"Expected 3920 rows, found {len(rows)}")

    claims = [row["claim"] for row in rows]
    if any(not claim for claim in claims):
        raise SystemExit("Blank claim found")
    dupes = [claim for claim, count in Counter(claims).items() if count > 1]
    if dupes:
        raise SystemExit(f"Duplicate claims found: {dupes[:5]}")

    for row in rows:
        for field in ("polysemy", "vagueness", "temporal_underspecification", "geo_underspecification"):
            value = float(row[field])
            if not math.isfinite(value) or not (0.0 <= value <= 1.0):
                raise SystemExit(f"Invalid numeric value for {field}: {row[field]}")
        for field in ("veracity", "label", "dataset", "split"):
            if row[field] == "":
                raise SystemExit(f"Blank {field} value")
    return len(rows)


def _write_status(payload: dict[str, object]) -> None:
    STATUS_PATH.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    if len(sys.argv) != 2:
        raise SystemExit("Usage: covidfact_claim_ambiguity_finalize.py <main_pid>")

    main_pid = int(sys.argv[1])
    while True:
        try:
            os_kill = subprocess.run(
                ["kill", "-0", str(main_pid)],
                cwd=REPO_ROOT,
                check=False,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        except Exception:
            os_kill = None
        if os_kill is None or os_kill.returncode != 0:
            break
        time.sleep(60)

    if INVALID_PATH.exists():
        with REPAIR_LOG_PATH.open("w", encoding="utf-8") as repair_log:
            subprocess.run(
                [
                    "python3",
                    "-u",
                    "scripts/claim_ambiguity.py",
                    "--output",
                    "data/experiments/covidfact/claim_ambiguity_full.csv",
                    "--repair-output",
                    "--repair-invalid",
                    "--invalid-log",
                    "data/experiments/covidfact/claim_ambiguity_full_invalid_claims.jsonl",
                    "--jobs",
                    "2",
                    "--polysemy-max-attempts",
                    "3",
                    "--log-every",
                    "50",
                ],
                cwd=REPO_ROOT,
                check=False,
                stdout=repair_log,
                stderr=subprocess.STDOUT,
            )

    result: dict[str, object] = {
        "csv": str(CSV_PATH.relative_to(REPO_ROOT)),
        "invalid_log": str(INVALID_PATH.relative_to(REPO_ROOT)),
    }
    remaining_invalid_rows = _remaining_invalid_rows(INVALID_PATH)
    result["remaining_invalid_rows"] = remaining_invalid_rows
    if remaining_invalid_rows:
        result["status"] = "invalid_remaining"
        _write_status(result)
        return

    rows = _validate_final_csv(CSV_PATH)
    result["status"] = "clean"
    result["rows"] = rows
    _write_status(result)


if __name__ == "__main__":
    main()
