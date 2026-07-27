"""Validate the finalized (few-shot, v1-inclusive) PROMPT_VARIANTS -- used
unchanged, exactly as shipped for CovidFact-100 -- against a fresh 100-claim
FEVER slice never used to design any few-shot example. This is the
out-of-sample generalization check: do the reliability numbers hold up on
claims/domain the examples weren't tuned on?

Output: data/prompt_sensitivity/<type>/<metric>_fever.csv (parallel to the
existing <metric>.csv, never overwriting it).

Usage:
    python3 run_fever_validation.py --metric all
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


def _fever_output_path(module):
    p = _ORIG_OUTPUT_PATH(module)
    return p.with_name(p.stem + "_fever" + p.suffix)


rps._output_path = _fever_output_path
rps.DEFAULT_INPUT = _REPO_ROOT / "sample_fever_100.csv"

if __name__ == "__main__":
    rps.main()
