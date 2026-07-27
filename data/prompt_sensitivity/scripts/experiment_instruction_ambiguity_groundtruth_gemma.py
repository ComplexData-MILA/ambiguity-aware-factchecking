"""gemma2:9b cross-model check for instruction_ambiguity's ground-truth-injected
CovidFact test (mirrors experiment_instruction_ambiguity_groundtruth.py,
model swapped to gemma2:9b, completing the 2x2 grid alongside the existing
FEVER gemma check).

Usage:
    python3 experiment_instruction_ambiguity_groundtruth_gemma.py
"""

from __future__ import annotations

import sys
from pathlib import Path

_SCRIPTS_DIR = Path(__file__).resolve().parent
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

import experiment_instruction_ambiguity_groundtruth as base  # noqa: E402

base.OLLAMA_MODEL = "gemma2:9b"
base.OUT_CSV = base._PROMPT_SENSITIVITY_DIR / "grounding" / "instruction_ambiguity_groundtruth_gemma_covid.csv"
base.OUT_SUMMARY = base._PROMPT_SENSITIVITY_DIR / "grounding" / "instruction_ambiguity_groundtruth_gemma_covid_summary.json"

if __name__ == "__main__":
    base.main()
