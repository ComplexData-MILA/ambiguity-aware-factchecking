"""gemma2:9b cross-model check for internal_contradiction's ground-truth-injected
FEVER test (mirrors experiment_internal_contradiction_groundtruth_fever.py,
model swapped to gemma2:9b). Calls the base module's run()/analyze() directly
with explicit args rather than monkeypatching module globals.

Usage:
    python3 experiment_internal_contradiction_groundtruth_fever_gemma.py
"""

from __future__ import annotations

import csv
import sys
import time
from pathlib import Path

_SCRIPTS_DIR = Path(__file__).resolve().parent
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

import experiment_internal_contradiction_groundtruth as base  # noqa: E402
import experiment_internal_contradiction_groundtruth_fever as fever  # noqa: E402

INPUT_CSV = fever.INPUT_CSV
OUT_CSV = base._PROMPT_SENSITIVITY_DIR / "reasoning" / "internal_contradiction_groundtruth_fever_gemma.csv"
OUT_SUMMARY = base._PROMPT_SENSITIVITY_DIR / "reasoning" / "internal_contradiction_groundtruth_fever_gemma_summary.json"
OLLAMA_MODEL = "gemma2:9b"


def main() -> None:
    if not base.can_reach_ollama("http://localhost:11434"):
        raise SystemExit("Ollama is not reachable.")
    with INPUT_CSV.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    cases = base.build_cases(rows)
    t0 = time.time()
    base.run(cases, model=OLLAMA_MODEL, out_csv=OUT_CSV)
    elapsed = time.time() - t0
    base.analyze(OUT_CSV, OUT_SUMMARY)
    print(f"Done in {elapsed:.1f}s", flush=True)


if __name__ == "__main__":
    main()
