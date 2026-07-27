"""Cross-model validation driver: runs the gemma2:9b-specific metric modules
(claim_geographic_underspecification_gemma.py, claim_temporal_underspecification_gemma.py
-- separate files with renamed JSON keys, see RESULTS.md for why) against
BOTH sample_100.csv (CovidFact) and sample_fever_100.csv (FEVER).

Output: data/prompt_sensitivity/claim/<metric>_gemma_covid.csv and
        data/prompt_sensitivity/claim/<metric>_gemma_fever.csv

Usage:
    python3 run_gemma_validation.py --metric geographic_underspecification
    python3 run_gemma_validation.py --metric all
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path
from typing import Any

try:
    csv.field_size_limit(sys.maxsize)
except OverflowError:
    csv.field_size_limit(2**31 - 1)

_SCRIPTS_DIR = Path(__file__).resolve().parent
_PROMPT_SENSITIVITY_DIR = _SCRIPTS_DIR.parent
_REPO_ROOT = _PROMPT_SENSITIVITY_DIR.parent.parent
for _p in (str(_SCRIPTS_DIR), str(_SCRIPTS_DIR / "metrics"), str(_REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from ollama_common import can_reach_ollama, parse_evidence_json  # noqa: E402

import claim_geographic_underspecification_gemma as geo_gemma  # noqa: E402
import claim_temporal_underspecification_gemma as time_gemma  # noqa: E402

METRIC_MODULES = {
    geo_gemma.METRIC_NAME: geo_gemma,
    time_gemma.METRIC_NAME: time_gemma,
}

DATASETS = {
    "covid": _REPO_ROOT / "sample_100.csv",
    "fever": _REPO_ROOT / "sample_fever_100.csv",
}


def run_metric_on_dataset(module: Any, dataset_label: str, input_path: Path) -> Path:
    out_path = _PROMPT_SENSITIVITY_DIR / module.AMBIGUITY_TYPE / f"{module.METRIC_NAME}_gemma_{dataset_label}.csv"
    fieldnames = ["claim_id", "claim", "variant", *module.RESULT_FIELDS, "raw", "error"]
    with input_path.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    n_variants = len(module.PROMPT_VARIANTS)
    total = len(rows) * n_variants
    done = 0
    with out_path.open("w", encoding="utf-8", newline="") as f_out:
        writer = csv.DictWriter(f_out, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            evidence = parse_evidence_json(str(row.get("evidence_json") or ""))
            cache: dict[str, Any] = {}
            for variant_idx in range(n_variants):
                variant = str(variant_idx + 1)
                done += 1
                result = module.run_variant(row, evidence, variant_idx, cache=cache)
                writer.writerow({"claim_id": row.get("claim_id", ""), "claim": row.get("claim", ""), "variant": variant, **result})
                if done % 25 == 0 or done == total:
                    print(f"[{module.METRIC_NAME}/{dataset_label}] {done}/{total}", flush=True)
    print(f"Wrote: {out_path.resolve()}", flush=True)
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--metric", action="append", choices=[*METRIC_MODULES.keys(), "all"])
    parser.add_argument("--dataset", action="append", choices=[*DATASETS.keys(), "all"])
    args = parser.parse_args()

    metrics = args.metric or ["all"]
    selected = list(METRIC_MODULES.keys()) if "all" in metrics else list(dict.fromkeys(metrics))
    datasets = args.dataset or ["all"]
    selected_ds = list(DATASETS.keys()) if "all" in datasets else list(dict.fromkeys(datasets))

    if not can_reach_ollama("http://localhost:11434"):
        raise SystemExit("Ollama is not reachable.")

    t0 = time.time()
    for name in selected:
        module = METRIC_MODULES[name]
        for ds_label in selected_ds:
            run_metric_on_dataset(module, ds_label, DATASETS[ds_label])
    elapsed = time.time() - t0
    print(f"Done: {len(selected)} metric(s) x {len(selected_ds)} dataset(s) in {elapsed:.1f}s", flush=True)


if __name__ == "__main__":
    main()
