"""Test whether fixing a bug in the shared (non-LLM) geographic_heuristics()
helper improves geographic_underspecification's cross-variant reliability.

Diagnosis (see RESULTS.md): the top-disagreement claims are dominated by
cases where geographic_heuristics() reports explicit_geo_anchor=False /
heuristic_M_geo=0.0 on claims that clearly DO have an anchor -- e.g. "Italian
doctors ..." or "... with the European Medicines Agency" -- because
PLACE_NAME_RE/EXPLICIT_LOCATION_RE only match bare place nouns (italy,
europe) not demonyms (italian, european) or institution names (European
Medicines Agency, WHO, FDA, EU). Every prompt variant sees this same wrong
hint; different phrasings may weight a wrong hint differently, which could
explain some of the cross-variant disagreement on exactly these claims.

This script does NOT touch src/input_layer/specification/geographic_underspecification.py
(production code) -- it patches a local copy of the anchor regex, recomputes
heuristics with the fix, and reruns the 3 currently-kept PROMPT_VARIANTS
(unchanged) against the same 100 claims to see if ICC(2,1) improves. If it
does, the src/ fix is proposed separately for explicit approval (it affects
the real pipeline, not just this test).

Output:
  data/prompt_sensitivity/claim/geographic_underspecification_fixed_heuristic.csv
  data/prompt_sensitivity/claim/fixed_heuristic_summary.json

Usage:
    python3 experiment_fixed_geo_heuristic.py
"""

from __future__ import annotations

import csv
import json
import re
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
    clean_claim,
    words_in_text,
)

sys.path.insert(0, str(_SCRIPTS_DIR / "metrics"))
from analyze_consistency import icc_2_1, _pearson_corr  # noqa: E402
import claim_geographic_underspecification as geo_module  # noqa: E402

INPUT_CSV = _REPO_ROOT / "sample_100.csv"

# Additive fix: same regexes as production, PLUS demonyms and common
# international institutions/orgs that the original list missed.
DEMONYM_RE = re.compile(
    r"\b(?:american|british|chinese|indian|italian|german|french|russian|japanese|korean|"
    r"canadian|australian|spanish|brazilian|mexican|ukrainian|iranian|iraqi|irish|swedish|"
    r"norwegian|polish|dutch|european|african|asian|african\s+union|european\s+union)\b",
    flags=re.IGNORECASE,
)
INSTITUTION_RE = re.compile(
    r"\b(?:who|cdc|fda|ema|eu|un|nih|nato|world\s+health\s+organization|"
    r"centers?\s+for\s+disease\s+control|food\s+and\s+drug\s+administration|"
    r"european\s+medicines\s+agency|european\s+union|united\s+nations|world\s+bank)\b",
)


def fixed_geographic_heuristics(claim: str) -> dict[str, Any]:
    from src.input_layer.specification.geographic_underspecification import (
        EXPLICIT_LOCATION_RE,
        PLACE_NAME_RE,
        VAGUE_LOCATION_RE,
        GEO_SENSITIVE_RE,
    )

    explicit_anchor = bool(
        EXPLICIT_LOCATION_RE.search(claim)
        or PLACE_NAME_RE.search(claim)
        or DEMONYM_RE.search(claim)
        or INSTITUTION_RE.search(claim)
    )
    vague_anchor = bool(VAGUE_LOCATION_RE.search(claim))
    sensitive = bool(GEO_SENSITIVE_RE.search(claim))
    geo_words = len(words_in_text(claim))
    return {
        "explicit_geo_anchor": explicit_anchor,
        "vague_geo_anchor": vague_anchor,
        "geo_sensitive_terms": sensitive,
        "geo_sensitive_density": 1.0 if sensitive else 0.0,
        "geo_word_count": geo_words,
        "heuristic_D_geo": 1.0 if explicit_anchor or vague_anchor or sensitive else 0.0,
        "heuristic_M_geo": 1.0 if explicit_anchor else 0.5 if vague_anchor else 0.0,
    }


def clamp01(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def run(rows: list[dict[str, Any]]) -> Path:
    out_path = _PROMPT_SENSITIVITY_DIR / "claim" / "geographic_underspecification_fixed_heuristic.csv"
    fieldnames = ["claim_id", "claim", "variant", "geographic_underspecification", "raw", "error"]
    variants = geo_module.PROMPT_VARIANTS
    total = len(rows) * len(variants)
    done = 0
    with out_path.open("w", encoding="utf-8", newline="") as f_out:
        writer = csv.DictWriter(f_out, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            claim_clean = clean_claim(str(row.get("claim") or ""))
            heuristics = fixed_geographic_heuristics(claim_clean)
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
                            system=geo_module.SYSTEM_MESSAGE,
                            user=user,
                            model=OLLAMA_MODEL,
                            base_url=None,
                            timeout_s=OLLAMA_TIMEOUT_S,
                            response_format=geo_module._JSON_SCHEMA,
                        ),
                        label="geo_fixed_heuristic",
                        attempts=3,
                        retry_sleep_s=2.0,
                    )
                    d_geo = clamp01(parse_float_key(content, "D_geo") or 0.0)
                    m_geo = clamp01(parse_float_key(content, "M_geo") or 0.0)
                    score = d_geo * (1.0 - m_geo)
                    writer.writerow(
                        {
                            "claim_id": row["claim_id"],
                            "claim": row["claim"],
                            "variant": variant,
                            "geographic_underspecification": score,
                            "raw": content,
                            "error": "",
                        }
                    )
                except Exception as e:  # noqa: BLE001
                    writer.writerow(
                        {
                            "claim_id": row["claim_id"],
                            "claim": row["claim"],
                            "variant": variant,
                            "geographic_underspecification": "unknown",
                            "raw": "",
                            "error": f"{type(e).__name__}: {e}",
                        }
                    )
                if done % 25 == 0 or done == total:
                    print(f"[geo_fixed_heuristic] {done}/{total}", flush=True)
    print(f"Wrote: {out_path.resolve()}", flush=True)
    return out_path


def analyze(out_path: Path, n_variants: int) -> dict[str, Any]:
    by_claim: dict[str, dict[int, float]] = {}
    n_errors = 0
    with out_path.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            if row.get("error") or row.get("geographic_underspecification") in ("", "unknown"):
                n_errors += 1
                continue
            by_claim.setdefault(row["claim_id"], {})[int(row["variant"])] = float(row["geographic_underspecification"])
    complete = [v for v in by_claim.values() if len(v) == n_variants]
    icc_rows = [[v[i] for i in range(1, n_variants + 1)] for v in complete]
    series = {i: [v[i] for v in complete] for i in range(1, n_variants + 1)}
    return {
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
    t0 = time.time()
    out_path = run(rows)
    elapsed = time.time() - t0
    summary = analyze(out_path, len(geo_module.PROMPT_VARIANTS))
    summary_path = _PROMPT_SENSITIVITY_DIR / "claim" / "fixed_heuristic_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"Done in {elapsed:.1f}s. Wrote: {summary_path.resolve()}", flush=True)


if __name__ == "__main__":
    main()
