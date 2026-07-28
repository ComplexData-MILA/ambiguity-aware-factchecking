"""One-off: cross-model (llama3.1:8b vs gemma2:9b) agreement per metric,
per dataset. Unlike the prompt-sensitivity table (agreement across variants
*within* one model), this aligns each model's variant-1 output on the SAME
claims and computes kappa (binary) / ICC(2,1) (continuous) between the two
models as the two "raters". The two models don't need to share the exact
variant index -- each side just needs one fixed prompt; variant 1 is used on
both sides for simplicity.
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

_SCRIPTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(_SCRIPTS_DIR))
import analyze_consistency as ac  # noqa: E402

_DIR = _SCRIPTS_DIR.parent


def load_rows(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def align_variant1(llama_path: Path, gemma_path: Path, key_fields: tuple[str, ...] = ("claim_id",)):
    llama_rows = [r for r in load_rows(llama_path) if r.get("variant") == "1"]
    gemma_rows = [r for r in load_rows(gemma_path) if r.get("variant") == "1"]
    if not llama_rows or not gemma_rows:
        return None
    llama_by_key = {tuple(r[k] for k in key_fields): r for r in llama_rows}
    gemma_by_key = {tuple(r[k] for k in key_fields): r for r in gemma_rows}
    common = sorted(set(llama_by_key) & set(gemma_by_key))
    if not common:
        return None
    return [(llama_by_key[k], gemma_by_key[k]) for k in common]


def cross_model_binary(llama_path: Path, gemma_path: Path, field: str, key_fields=("claim_id",)) -> tuple[float | None, int]:
    pairs = align_variant1(llama_path, gemma_path, key_fields)
    if not pairs:
        return None, 0
    rows: list[list[int]] = []
    for l_row, g_row in pairs:
        try:
            lv = int(float(l_row[field]))
            gv = int(float(g_row[field]))
        except (ValueError, KeyError):
            continue
        rows.append([lv, gv])
    if len(rows) < 2:
        return None, len(rows)
    return ac.fleiss_kappa(rows), len(rows)


def cross_model_continuous(llama_path: Path, gemma_path: Path, field: str, key_fields=("claim_id",)) -> tuple[float | None, int]:
    pairs = align_variant1(llama_path, gemma_path, key_fields)
    if not pairs:
        return None, 0
    rows: list[list[float]] = []
    for l_row, g_row in pairs:
        try:
            lv = float(l_row[field])
            gv = float(g_row[field])
        except (ValueError, KeyError):
            continue
        rows.append([lv, gv])
    if len(rows) < 2:
        return None, len(rows)
    return ac.icc_2_1(rows), len(rows)


# metric -> (ambiguity_type, field, kind, llama_suffix_covid, gemma_suffix_covid, llama_suffix_fever, gemma_suffix_fever, key_fields)
STANDARD_METRICS = {
    "false_attribution": ("grounding", "phi_fa", "continuous", "", "_gemma_covid", "_fever", "_gemma_fever"),
    "ambiguity_awareness_failure": ("reasoning", "ambiguity_awareness_failure", "binary", "", "_gemma_covid", "_fever", "_gemma_fever"),
    "evidence_reasoning_failure": ("reasoning", "phi_er", "binary", "", "_gemma_covid", "_fever", "_gemma_fever"),
    "temporal_reasoning_failure": ("reasoning", "phi_tr", "binary", "", "_gemma_covid", "_fever", "_gemma_fever"),
    "lexical_polysemy": ("claim", "claim_level_score_approx", "continuous", "", "_gemma_covid", "_fever", "_gemma_fever"),
    "geographic_underspecification": ("claim", "geographic_underspecification", "continuous", "", "_gemma_covid", "_fever", "_gemma_fever"),
    "temporal_underspecification": ("claim", "temporal_underspecification", "continuous", "", "_gemma_covid", "_fever", "_gemma_fever"),
}

results: dict[str, dict[str, tuple[float | None, int]]] = {}

for metric, (atype, field, kind, ls_c, gs_c, ls_f, gs_f) in STANDARD_METRICS.items():
    results[metric] = {}
    llama_covid = _DIR / atype / f"{metric}{ls_c}.csv"
    gemma_covid = _DIR / atype / f"{metric}{gs_c}.csv"
    llama_fever = _DIR / atype / f"{metric}{ls_f}.csv"
    gemma_fever = _DIR / atype / f"{metric}{gs_f}.csv"
    fn = cross_model_binary if kind == "binary" else cross_model_continuous
    results[metric]["covid"] = fn(llama_covid, gemma_covid, field)
    results[metric]["fever"] = fn(llama_fever, gemma_fever, field)

# instruction_ambiguity: ground-truth-injected framework (phi_ti), key = (claim_id, mutation)
ia_llama_covid = _DIR / "grounding" / "instruction_ambiguity_groundtruth.csv"
ia_gemma_covid = _DIR / "grounding" / "instruction_ambiguity_groundtruth_gemma_covid.csv"
ia_llama_fever = _DIR / "grounding" / "instruction_ambiguity_groundtruth_fever.csv"
ia_gemma_fever = _DIR / "grounding" / "instruction_ambiguity_groundtruth_fever_gemma.csv"
results["instruction_ambiguity"] = {
    "covid": cross_model_binary(ia_llama_covid, ia_gemma_covid, "phi_ti", key_fields=("claim_id", "mutation")),
    "fever": cross_model_binary(ia_llama_fever, ia_gemma_fever, "phi_ti", key_fields=("claim_id", "mutation")),
}

# internal_contradiction: ground-truth-injected framework (phi_ic), production
# prompt = variant 3 (reword B) not variant 1 -- override alignment manually.
def cross_model_ic(llama_path: Path, gemma_path: Path) -> tuple[float | None, int]:
    llama_rows = [r for r in load_rows(llama_path) if r.get("variant") == "3"]
    gemma_rows = [r for r in load_rows(gemma_path) if r.get("variant") == "3"]
    if not llama_rows or not gemma_rows:
        return None, 0
    llama_by_key = {(r["claim_id"], r["mutation"]): r for r in llama_rows}
    gemma_by_key = {(r["claim_id"], r["mutation"]): r for r in gemma_rows}
    common = sorted(set(llama_by_key) & set(gemma_by_key))
    rows: list[list[int]] = []
    for k in common:
        try:
            lv = int(float(llama_by_key[k]["phi_ic"]))
            gv = int(float(gemma_by_key[k]["phi_ic"]))
        except (ValueError, KeyError):
            continue
        rows.append([lv, gv])
    if len(rows) < 2:
        return None, len(rows)
    return ac.fleiss_kappa(rows), len(rows)


ic_llama_covid = _DIR / "reasoning" / "internal_contradiction_groundtruth.csv"
ic_gemma_covid = _DIR / "reasoning" / "internal_contradiction_groundtruth_gemma_covid.csv"
ic_llama_fever = _DIR / "reasoning" / "internal_contradiction_groundtruth_fever.csv"
ic_gemma_fever = _DIR / "reasoning" / "internal_contradiction_groundtruth_fever_gemma.csv"
results["internal_contradiction"] = {
    "covid": cross_model_ic(ic_llama_covid, ic_gemma_covid),
    "fever": cross_model_ic(ic_llama_fever, ic_gemma_fever),
}

print(f"{'metric':<32}{'covid (n)':>20}{'fever (n)':>20}")
for metric, combos in results.items():
    covid_val, covid_n = combos["covid"]
    fever_val, fever_n = combos["fever"]
    covid_s = f"{covid_val:.3f} (n={covid_n})" if covid_val is not None else f"NULL (n={covid_n})"
    fever_s = f"{fever_val:.3f} (n={fever_n})" if fever_val is not None else f"NULL (n={fever_n})"
    print(f"{metric:<32}{covid_s:>20}{fever_s:>20}")
