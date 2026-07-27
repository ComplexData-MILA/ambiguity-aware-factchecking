"""Test whether adding few-shot worked examples improves cross-variant
reliability for geographic_underspecification and temporal_underspecification
on llama3.1:8b -- the model and the true original prompt stay fixed
throughout (per project rule: always compare against the original prompt
that generated the cross-dataset results, and stay on llama3.1:8b).

Motivation: lexical_polysemy is the best-performing claim-level metric
(ICC 0.744) and is the only one of the 3 claim metrics whose prompt includes
few-shot worked examples. geographic_underspecification (0.569) and
temporal_underspecification (0.549) have none -- just abstract scoring
rules. Three earlier fixes already failed on llama3.1:8b (paragraph-only
restructuring: flat/worse; criterion tightening on reasoning metrics: worse;
geo-heuristic bug fix: flat, +0.01 ICC) -- this tests a structurally
different lever (concrete calibration examples) rather than more wording
changes to the abstract rules.

The SAME identical example block (not restyled per variant) is appended
verbatim to all 3 currently-kept variants -- including the true original v1
-- so the test isolates "do examples help" without confounding it with
restyling. Heuristic-signal computation is unchanged (uses the ORIGINAL,
unpatched geographic_heuristics/temporal_heuristics -- the geo-heuristic-bug
fix already tested separately and didn't help, so it is not combined here).

Output:
  data/prompt_sensitivity/claim/{metric}_fewshot.csv
  data/prompt_sensitivity/claim/fewshot_summary.json

Usage:
    python3 experiment_fewshot_calibration.py
"""

from __future__ import annotations

import csv
import json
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
for _p in (str(_SCRIPTS_DIR), str(_REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from ollama_common import (  # noqa: E402
    OLLAMA_MODEL,
    OLLAMA_TIMEOUT_S,
    call_with_retries,
    can_reach_ollama,
    ollama_chat,
    parse_float_key,
)
from src.input_layer.specification.geographic_underspecification import (  # noqa: E402
    clean_claim as clean_claim_geo,
    geographic_heuristics,
)
from src.input_layer.specification.temporal_underspecification import (  # noqa: E402
    clean_claim as clean_claim_time,
    temporal_heuristics,
)

sys.path.insert(0, str(_SCRIPTS_DIR / "metrics"))
from analyze_consistency import icc_2_1, _pearson_corr  # noqa: E402
import claim_geographic_underspecification as geo_module  # noqa: E402
import claim_temporal_underspecification as time_module  # noqa: E402

INPUT_CSV = _REPO_ROOT / "sample_100.csv"

GEO_EXAMPLES = (
    "\n\nWorked examples (for calibration only -- score the actual claim below independently):\n"
    'Claim: "The unemployment rate in France reached 8% in 2023." -> {"D_geo": 1.0, "M_geo": 1.0} '
    "(explicit named place \"France\"; the statistic is inherently location-dependent, but since it "
    "IS anchored, underspecification is low).\n"
    'Claim: "The FDA approved a new vaccine for use in the United States." -> {"D_geo": 1.0, '
    '"M_geo": 1.0} (explicit anchor: a named institution/country counts as an explicit anchor, not '
    "just a bare place name).\n"
    'Claim: "Hospitals do not have enough beds to handle a severe pandemic outbreak." -> '
    '{"D_geo": 0.8, "M_geo": 0.0} (no place or institution named anywhere -- hospital capacity is '
    "genuinely jurisdiction-sensitive policy, so this IS underspecified).\n"
    'Claim: "The rat brain vasculature expresses ACE2 receptors that facilitate viral entry." -> '
    '{"D_geo": 0.0, "M_geo": 0.0} (no anchor, but also no geographic dependence at all -- this is a '
    "biological finding true regardless of location, so underspecification is low despite the "
    "missing anchor).\n"
    'Claim: "Vaccination rates have increased across several countries this year." -> '
    '{"D_geo": 1.0, "M_geo": 0.5} ("several countries" is a vague, not explicit, anchor).\n'
)

TIME_EXAMPLES = (
    "\n\nWorked examples (for calibration only -- score the actual claim below independently):\n"
    'Claim: "Unemployment in the US reached 14.7% in April 2020." -> {"D_time": 1.0, "M_time": 1.0} '
    "(explicit date \"April 2020\"; the statistic changes over time, but since it IS anchored, "
    "underspecification is low).\n"
    'Claim: "The president is popular." -> {"D_time": 1.0, "M_time": 0.0} (no date/time reference '
    "anywhere -- approval ratings genuinely change over time, so this IS underspecified).\n"
    'Claim: "Water boils at 100 degrees Celsius at sea level." -> {"D_time": 0.0, "M_time": 0.0} '
    "(no anchor, but also no temporal dependence at all -- a physical constant true at any time, so "
    "underspecification is low despite the missing anchor).\n"
    'Claim: "Cases have recently increased." -> {"D_time": 1.0, "M_time": 0.5} ("recently" is a '
    "vague, not explicit, anchor).\n"
    'Claim: "SARS-CoV-2 entry factors are expressed in rat brain vasculature." -> {"D_time": 0.0, '
    '"M_time": 0.0} (no anchor, but a biological finding true regardless of when it is observed, so '
    "underspecification is low).\n"
)

SPECS = [
    ("geographic_underspecification", geo_module, GEO_EXAMPLES, clean_claim_geo, geographic_heuristics, "D_geo", "M_geo"),
    ("temporal_underspecification", time_module, TIME_EXAMPLES, clean_claim_time, temporal_heuristics, "D_time", "M_time"),
]


def clamp01(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def run_metric(metric_key, module, examples, clean_claim, heuristics_fn, d_key, m_key, rows) -> Path:
    out_path = _PROMPT_SENSITIVITY_DIR / "claim" / f"{metric_key}_fewshot.csv"
    fieldnames = ["claim_id", "claim", "variant", metric_key, "raw", "error"]
    variants = [v + examples for v in module.PROMPT_VARIANTS]
    n_variants = len(variants)
    total = len(rows) * n_variants
    done = 0
    with out_path.open("w", encoding="utf-8", newline="") as f_out:
        writer = csv.DictWriter(f_out, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            claim_clean = clean_claim(str(row.get("claim") or ""))
            heuristics = heuristics_fn(claim_clean)
            heuristics_text = json.dumps(heuristics, ensure_ascii=False)
            data_block = (
                "Claim:\n" + claim_clean + "\n\n"
                "Heuristic signals:\n" + heuristics_text + "\n\n"
                "Respond with JSON only."
            )
            for variant_idx, variant_prompt in enumerate(variants):
                variant = str(variant_idx + 1)
                done += 1
                user = variant_prompt + "\n\n" + data_block
                try:
                    content = call_with_retries(
                        lambda: ollama_chat(
                            system=module.SYSTEM_MESSAGE,
                            user=user,
                            model=OLLAMA_MODEL,
                            base_url=None,
                            timeout_s=OLLAMA_TIMEOUT_S,
                            response_format=module._JSON_SCHEMA,
                        ),
                        label=f"{metric_key}_fewshot",
                        attempts=3,
                        retry_sleep_s=2.0,
                    )
                    d_val = clamp01(parse_float_key(content, d_key) or 0.0)
                    m_val = clamp01(parse_float_key(content, m_key) or 0.0)
                    score = d_val * (1.0 - m_val)
                    writer.writerow(
                        {"claim_id": row["claim_id"], "claim": row["claim"], "variant": variant, metric_key: score, "raw": content, "error": ""}
                    )
                except Exception as e:  # noqa: BLE001
                    writer.writerow(
                        {"claim_id": row["claim_id"], "claim": row["claim"], "variant": variant, metric_key: "unknown", "raw": "", "error": f"{type(e).__name__}: {e}"}
                    )
                if done % 25 == 0 or done == total:
                    print(f"[{metric_key}] {done}/{total}", flush=True)
    print(f"Wrote: {out_path.resolve()}", flush=True)
    return out_path


def analyze(metric_key: str, out_path: Path, n_variants: int) -> dict[str, Any]:
    by_claim: dict[str, dict[int, float]] = {}
    n_errors = 0
    with out_path.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            if row.get("error") or row.get(metric_key) in ("", "unknown"):
                n_errors += 1
                continue
            by_claim.setdefault(row["claim_id"], {})[int(row["variant"])] = float(row[metric_key])
    complete = [v for v in by_claim.values() if len(v) == n_variants]
    icc_rows = [[v[i] for i in range(1, n_variants + 1)] for v in complete]
    series = {i: [v[i] for v in complete] for i in range(1, n_variants + 1)}
    return {
        "metric": metric_key,
        "n_claims_complete": len(complete),
        "n_rows_with_errors": n_errors,
        "correlations_vs_variant_1": {
            f"variant_1_vs_variant_{i}": _pearson_corr(series[1], series[i]) for i in range(2, n_variants + 1)
        },
        "icc_2_1": icc_2_1(icc_rows),
    }


def main() -> None:
    if not can_reach_ollama("http://localhost:11434"):
        raise SystemExit("Ollama is not reachable.")
    with INPUT_CSV.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))

    summaries = {}
    t0 = time.time()
    for metric_key, module, examples, clean_claim, heuristics_fn, d_key, m_key in SPECS:
        out_path = run_metric(metric_key, module, examples, clean_claim, heuristics_fn, d_key, m_key, rows)
        summaries[metric_key] = analyze(metric_key, out_path, len(module.PROMPT_VARIANTS))
    elapsed = time.time() - t0

    summary_path = _PROMPT_SENSITIVITY_DIR / "claim" / "fewshot_summary.json"
    summary_path.write_text(json.dumps(summaries, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summaries, indent=2))
    print(f"Done in {elapsed:.1f}s. Wrote: {summary_path.resolve()}", flush=True)


if __name__ == "__main__":
    main()
