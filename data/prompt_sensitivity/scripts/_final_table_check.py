"""One-off: recompute kappa/ICC live from the actual CSVs for every
(metric, dataset, model) combination currently collected, so the final
table is verified against real data rather than hand-copied prose."""
from __future__ import annotations

import csv
import sys
from pathlib import Path

_SCRIPTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(_SCRIPTS_DIR))
import analyze_consistency as ac  # noqa: E402

_DIR = _SCRIPTS_DIR.parent

# metric -> (ambiguity_type, field, kind, suffix_map)
# suffix_map: combo_label -> filename suffix (None = no suffix / base file)
METRICS = {
    "false_attribution": ("grounding", "phi_fa", "continuous"),
    "instruction_ambiguity": ("grounding", "phi_ti", "binary"),  # handled separately (groundtruth)
    "ambiguity_awareness_failure": ("reasoning", "ambiguity_awareness_failure", "binary"),
    "evidence_reasoning_failure": ("reasoning", "phi_er", "binary"),
    "temporal_reasoning_failure": ("reasoning", "phi_tr", "binary"),
    "lexical_polysemy": ("claim", "claim_level_score_approx", "continuous"),
    "geographic_underspecification": ("claim", "geographic_underspecification", "continuous"),
    "temporal_underspecification": ("claim", "temporal_underspecification", "continuous"),
}

COMBOS = {
    "llama_covid": "",
    "llama_fever": "_fever",
    "gemma_covid": "_gemma_covid",
    "gemma_fever": "_gemma_fever",
}


def load_rows(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


results: dict[str, dict[str, float | None]] = {}
for metric, (atype, field, kind) in METRICS.items():
    results[metric] = {}
    for combo, suffix in COMBOS.items():
        path = _DIR / atype / f"{metric}{suffix}.csv"
        rows = load_rows(path)
        if not rows:
            results[metric][combo] = None
            continue
        if kind == "binary":
            summary = ac.analyze_binary_metric(metric, field, rows)["summary"]
            results[metric][combo] = summary["fleiss_kappa"]
        else:
            summary = ac.analyze_continuous_metric(metric, field, rows)["summary"]
            results[metric][combo] = summary["icc_2_1"]

print(f"{'metric':<32}{'llama_covid':>14}{'llama_fever':>14}{'gemma_covid':>14}{'gemma_fever':>14}")
for metric, combos in results.items():
    row = f"{metric:<32}"
    for combo in ("llama_covid", "llama_fever", "gemma_covid", "gemma_fever"):
        v = combos[combo]
        row += f"{v:>14.3f}" if v is not None else f"{'--':>14}"
    print(row)
