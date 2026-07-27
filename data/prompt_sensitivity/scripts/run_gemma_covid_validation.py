"""Cross-model check on CovidFact for the metrics that use the standard
multi-variant reliability framework and don't need a key-renamed gemma
variant (false_attribution, ambiguity_awareness_failure,
evidence_reasoning_failure, temporal_reasoning_failure, lexical_polysemy).
geographic/temporal_underspecification already have gemma-covid data via
their key-renamed sandbox modules (run_gemma_validation.py);
instruction_ambiguity/internal_contradiction use the ground-truth-injected
harness instead (see experiment_*_groundtruth_gemma.py).

Runs the EXACT current production PROMPT_VARIANTS (unchanged) against
sample_100.csv (CovidFact) with gemma2:9b, writing to
<metric>_gemma_covid.csv (parallel to <metric>.csv, never overwriting the
llama3.1:8b data).

Usage:
    python3 run_gemma_covid_validation.py --metric false_attribution --metric ambiguity_awareness_failure --metric evidence_reasoning_failure --metric temporal_reasoning_failure --metric lexical_polysemy
"""

from __future__ import annotations

import sys
from pathlib import Path

_SCRIPTS_DIR = Path(__file__).resolve().parent
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

import run_prompt_sensitivity as rps  # noqa: E402

_ORIG_OUTPUT_PATH = rps._output_path


def _gemma_covid_output_path(module):
    p = _ORIG_OUTPUT_PATH(module)
    return p.with_name(p.stem + "_gemma_covid" + p.suffix)


rps._output_path = _gemma_covid_output_path
rps.OLLAMA_MODEL = "gemma2:9b"

if __name__ == "__main__":
    sys.argv = [sys.argv[0]] + (sys.argv[1:] if any(a.startswith("--ollama-model") for a in sys.argv[1:]) else sys.argv[1:] + ["--ollama-model", "gemma2:9b"])
    rps.main()
