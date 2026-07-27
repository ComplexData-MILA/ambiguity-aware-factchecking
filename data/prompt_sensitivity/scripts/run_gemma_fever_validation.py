"""Cross-model check for the 7 metrics that don't need a key-renamed gemma
variant (false_attribution, instruction_ambiguity, ambiguity_awareness_failure,
evidence_reasoning_failure, internal_contradiction, temporal_reasoning_failure,
lexical_polysemy) -- these use binary (phi_*, alpha, supports_any) or
list-based (lexical_polysemy's "ambiguous": [...]) schemas, spot-checked
directly against gemma2:9b with no D_time/M_time-style naming issue found.

Runs the EXACT current production PROMPT_VARIANTS (unchanged) against
sample_fever_100.csv with gemma2:9b, writing to <metric>_gemma_fever.csv
(parallel to <metric>_fever.csv, never overwriting the llama3.1:8b data).

Usage:
    python3 run_gemma_fever_validation.py --metric all
"""

from __future__ import annotations

import sys
from pathlib import Path

_SCRIPTS_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _SCRIPTS_DIR.parents[1].parent
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

import run_prompt_sensitivity as rps  # noqa: E402

_ORIG_OUTPUT_PATH = rps._output_path


def _gemma_fever_output_path(module):
    p = _ORIG_OUTPUT_PATH(module)
    return p.with_name(p.stem + "_gemma_fever" + p.suffix)


rps._output_path = _gemma_fever_output_path
rps.DEFAULT_INPUT = _REPO_ROOT / "sample_fever_100.csv"
rps.OLLAMA_MODEL = "gemma2:9b"

if __name__ == "__main__":
    sys.argv = [sys.argv[0]] + (sys.argv[1:] if any(a.startswith("--ollama-model") for a in sys.argv[1:]) else sys.argv[1:] + ["--ollama-model", "gemma2:9b"])
    rps.main()
