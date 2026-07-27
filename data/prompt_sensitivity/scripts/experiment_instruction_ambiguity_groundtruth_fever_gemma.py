"""gemma2:9b cross-model check for instruction_ambiguity's ground-truth-injected
FEVER test (mirrors experiment_instruction_ambiguity_groundtruth_fever.py,
model swapped to gemma2:9b).

Usage:
    python3 experiment_instruction_ambiguity_groundtruth_fever_gemma.py
"""

from __future__ import annotations

import sys
from pathlib import Path

_SCRIPTS_DIR = Path(__file__).resolve().parent
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

import experiment_instruction_ambiguity_groundtruth_fever as base  # noqa: E402

base.OLLAMA_MODEL = "gemma2:9b"
base.OUT_CSV = base._PROMPT_SENSITIVITY_DIR / "grounding" / "instruction_ambiguity_groundtruth_fever_gemma.csv"
base.OUT_SUMMARY = base._PROMPT_SENSITIVITY_DIR / "grounding" / "instruction_ambiguity_groundtruth_fever_gemma_summary.json"

if __name__ == "__main__":
    base.main()
