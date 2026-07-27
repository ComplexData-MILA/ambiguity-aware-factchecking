"""Experiment: does holding *structure* fixed (paragraph-only, no checklist/
question-first variants) and only varying wording/synonyms improve cross-
variant reliability, vs. the style-diverse 3-variant sets already finalized
in metrics/claim_geographic_underspecification.py and
metrics/claim_temporal_underspecification.py?

Hypothesis (from RESULTS.md): those two metrics still have the lowest ICC
(0.569 / 0.549) among the pruned trios. This tests whether that's driven by
*structural* variation (paragraph vs checklist vs question-first) rather than
by wording/synonym choice alone.

p1 in each set is the verbatim original v1 (kept as an anchor so results are
comparable to the finalized run); p2/p3 are new paragraph-form rewrites that
preserve identical criteria/anchors/schema, changing only word choice and
sentence order.

Output:
  data/prompt_sensitivity/claim/{metric}_paragraph_only.csv
  data/prompt_sensitivity/claim/{metric}_paragraph_only_summary.json

Usage:
    python3 experiment_paragraph_only.py
"""

from __future__ import annotations

import csv
import json
import os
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

INPUT_CSV = _REPO_ROOT / "sample_100.csv"

GEO_SYSTEM_MESSAGE = (
    "You are a strict geographic underspecification judge. "
    "Return only valid JSON with keys: D_geo and M_geo. "
    "No explanations, no markdown, no code fences."
)
GEO_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {"D_geo": {"type": "number"}, "M_geo": {"type": "number"}},
    "required": ["D_geo", "M_geo"],
    "additionalProperties": False,
}
GEO_VARIANTS: list[str] = [
    # p1: verbatim original v1 (anchor, unchanged from the finalized trio).
    (
        "You are a geographic underspecification judge for factual claims. Given a claim and "
        "heuristic indicators, assign two scores between 0 and 1: D_geo(c) for geographic "
        "dependence and M_geo(c) for geographic specification. Use 1.0 for an explicit geographic "
        "anchor, 0.5 for a vague geographic anchor, and 0.0 for no anchor. Use 1.0 for claims whose "
        "truth is highly location dependent, 0.8 for claims that are likely jurisdiction-sensitive, "
        "and 0.0 for location-invariant claims. Return only valid JSON with keys: D_geo, M_geo."
    ),
    # p2: paragraph, synonym-only rewrite (same order, same criteria).
    (
        "You act as a judge assessing geographic underspecification in factual claims. Using the "
        "claim and the provided heuristic indicators, produce two values between 0 and 1: D_geo(c), "
        "representing geographic dependence, and M_geo(c), representing geographic specification. "
        "Assign M_geo a value of 1.0 when there is a clear, explicit geographic anchor, 0.5 when the "
        "anchor is only vaguely stated, and 0.0 when no geographic anchor is present. Assign D_geo a "
        "value of 1.0 when the claim's truth is strongly tied to location, 0.8 when it is probably "
        "sensitive to jurisdiction, and 0.0 when the claim's truth does not vary by location. "
        "Respond with valid JSON only, containing the keys D_geo and M_geo."
    ),
    # p3: paragraph, synonym-only rewrite (different sentence order, same criteria).
    (
        "Evaluate the claim below for geographic underspecification. You will produce two numeric "
        "scores in the 0-1 range: M_geo(c) reflects how specifically the claim is anchored to a "
        "place, and D_geo(c) reflects how much the claim's actual truth hinges on geography. For "
        "M_geo, use 1.0 if a specific place is explicitly named, 0.5 if the location reference is "
        "vague, and 0.0 if none is given. For D_geo, use 1.0 if truth is highly dependent on where "
        "it occurs, 0.8 if it's plausibly affected by local jurisdiction or policy, and 0.0 if "
        "location makes no difference. Only return valid JSON with the D_geo and M_geo keys — "
        "nothing else."
    ),
]

TIME_SYSTEM_MESSAGE = (
    "You are a strict temporal underspecification judge. "
    "Return only valid JSON with keys: D_time and M_time. "
    "No explanations, no markdown, no code fences."
)
TIME_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {"D_time": {"type": "number"}, "M_time": {"type": "number"}},
    "required": ["D_time", "M_time"],
    "additionalProperties": False,
}
TIME_VARIANTS: list[str] = [
    # p1: verbatim original v1 (anchor, unchanged from the finalized trio).
    (
        "You are a temporal underspecification judge for factual claims. Given a claim and "
        "heuristic indicators, assign two scores between 0 and 1: D_time(c) for temporal "
        "dependence and M_time(c) for temporal specification. Use 1.0 for an explicit temporal "
        "anchor, 0.5 for a vague temporal anchor, and 0.0 for no anchor. Use 1.0 for claims whose "
        "truth is highly time dependent, 0.8 for claims that are likely time sensitive, and 0.0 "
        "for time-invariant claims. Return only valid JSON with keys: D_time, M_time."
    ),
    # p2: paragraph, synonym-only rewrite (same order, same criteria).
    (
        "You act as a judge assessing temporal underspecification in factual claims. Using the "
        "claim and the provided heuristic indicators, produce two values between 0 and 1: D_time(c), "
        "representing temporal dependence, and M_time(c), representing temporal specification. "
        "Assign M_time a value of 1.0 when there is a clear, explicit temporal anchor (a date, "
        "year, or specific time reference), 0.5 when the anchor is only vaguely stated (e.g. "
        "'recently'), and 0.0 when no temporal anchor is present. Assign D_time a value of 1.0 when "
        "the claim's truth is strongly tied to timing, 0.8 when it is probably time-sensitive, and "
        "0.0 when the claim's truth does not vary over time. Respond with valid JSON only, "
        "containing the keys D_time and M_time."
    ),
    # p3: paragraph, synonym-only rewrite (different sentence order, same criteria).
    (
        "Evaluate the claim below for temporal underspecification. You will produce two numeric "
        "scores in the 0-1 range: M_time(c) reflects how specifically the claim is anchored in "
        "time, and D_time(c) reflects how much the claim's actual truth hinges on timing. For "
        "M_time, use 1.0 if a specific date or time is explicitly named, 0.5 if the time reference "
        "is vague, and 0.0 if none is given. For D_time, use 1.0 if truth is highly dependent on "
        "when it occurs, 0.8 if it's plausibly time-sensitive, and 0.0 if timing makes no "
        "difference. Only return valid JSON with the D_time and M_time keys — nothing else."
    ),
]


def clamp01(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def run_one(metric_key: str, variants, system_message, schema, clean_claim, heuristics_fn, rows):
    ambiguity_type = "claim"
    out_path = _PROMPT_SENSITIVITY_DIR / ambiguity_type / f"{metric_key}_paragraph_only.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["claim_id", "claim", "variant", metric_key, "d_or_m_raw", "error"]

    total_calls = len(rows) * len(variants)
    done = 0
    with out_path.open("w", encoding="utf-8", newline="") as f_out:
        writer = csv.DictWriter(f_out, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            claim_id = str(row.get("claim_id") or "")
            claim = str(row.get("claim") or "")
            claim_clean = clean_claim(claim)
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
                            system=system_message,
                            user=user,
                            model=OLLAMA_MODEL,
                            base_url=None,
                            timeout_s=OLLAMA_TIMEOUT_S,
                            response_format=schema,
                        ),
                        label=f"{metric_key}_paragraph_only",
                        attempts=3,
                        retry_sleep_s=2.0,
                    )
                    dkey = "D_geo" if metric_key == "geographic_underspecification" else "D_time"
                    mkey = "M_geo" if metric_key == "geographic_underspecification" else "M_time"
                    d_val = clamp01(parse_float_key(content, dkey) or 0.0)
                    m_val = clamp01(parse_float_key(content, mkey) or 0.0)
                    score = d_val * (1.0 - m_val)
                    writer.writerow(
                        {
                            "claim_id": claim_id,
                            "claim": claim,
                            "variant": variant,
                            metric_key: score,
                            "d_or_m_raw": content,
                            "error": "",
                        }
                    )
                except Exception as e:  # noqa: BLE001
                    writer.writerow(
                        {
                            "claim_id": claim_id,
                            "claim": claim,
                            "variant": variant,
                            metric_key: "unknown",
                            "d_or_m_raw": "",
                            "error": f"{type(e).__name__}: {e}",
                        }
                    )
                if done % 25 == 0 or done == total_calls:
                    print(f"[{metric_key}] {done}/{total_calls}", flush=True)
    print(f"Wrote: {out_path.resolve()}", flush=True)
    return out_path


def analyze(metric_key: str, out_path: Path, n_variants: int) -> dict[str, Any]:
    by_claim: dict[str, dict[int, float]] = {}
    n_errors = 0
    with out_path.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            cid = row["claim_id"]
            v = int(row["variant"])
            raw = row.get(metric_key, "")
            if row.get("error") or raw in ("", "unknown"):
                n_errors += 1
                continue
            by_claim.setdefault(cid, {})[v] = float(raw)

    complete = [vals for vals in by_claim.values() if len(vals) == n_variants]
    icc_rows = [[vals[v] for v in range(1, n_variants + 1)] for vals in complete]
    series = {v: [vals[v] for vals in complete] for v in range(1, n_variants + 1)}
    corr_1_2 = _pearson_corr(series[1], series[2]) if complete else None
    corr_1_3 = _pearson_corr(series[1], series[3]) if complete else None
    stdevs = []
    ranges = []
    import statistics as _st
    for vals in complete:
        row_vals = [vals[v] for v in range(1, n_variants + 1)]
        stdevs.append(_st.pstdev(row_vals))
        ranges.append(max(row_vals) - min(row_vals))

    summary = {
        "metric": metric_key,
        "variant_style": "paragraph_only_synonym_rewrite",
        "n_claims_complete": len(complete),
        "n_rows_with_errors": n_errors,
        "mean_stdev": (sum(stdevs) / len(stdevs)) if stdevs else None,
        "mean_range": (sum(ranges) / len(ranges)) if ranges else None,
        "correlations_vs_variant_1": {"variant_1_vs_variant_2": corr_1_2, "variant_1_vs_variant_3": corr_1_3},
        "icc_2_1": icc_2_1(icc_rows),
    }
    return summary


def main() -> None:
    if not can_reach_ollama("http://localhost:11434"):
        raise SystemExit("Ollama is not reachable.")
    with INPUT_CSV.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))

    t0 = time.time()
    geo_path = run_one(
        "geographic_underspecification", GEO_VARIANTS, GEO_SYSTEM_MESSAGE, GEO_JSON_SCHEMA,
        clean_claim_geo, geographic_heuristics, rows,
    )
    time_path = run_one(
        "temporal_underspecification", TIME_VARIANTS, TIME_SYSTEM_MESSAGE, TIME_JSON_SCHEMA,
        clean_claim_time, temporal_heuristics, rows,
    )
    elapsed = time.time() - t0

    summaries = {
        "geographic_underspecification": analyze("geographic_underspecification", geo_path, len(GEO_VARIANTS)),
        "temporal_underspecification": analyze("temporal_underspecification", time_path, len(TIME_VARIANTS)),
    }
    summary_path = _PROMPT_SENSITIVITY_DIR / "claim" / "paragraph_only_summary.json"
    summary_path.write_text(json.dumps(summaries, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summaries, indent=2))
    print(f"Done in {elapsed:.1f}s. Wrote: {summary_path.resolve()}", flush=True)


if __name__ == "__main__":
    main()
