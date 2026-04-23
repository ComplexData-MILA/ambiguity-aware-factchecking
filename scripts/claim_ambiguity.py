#!/usr/bin/env python3
"""Run semantic + specification ambiguity scorers on a claim JSONL file.

For each row, scores:
- temporal underspecification
- geographic underspecification
- vagueness (lexicon)
- lexical polysemy (Ollama)

Default input: ``data/fever_claims_slice_300.jsonl`` (repo root).
Default output: CSV with columns ``claim``, ``veracity``, ``polysemy``,
``vagueness``, ``temporal_underspecification``, ``geo_underspecification``, plus
optional ``label``, ``dataset``, ``split`` when present in the input.

Logs: startup banner (paths, models), per-claim progress with ``[i/n]`` and
percentage, and a final line with the results path. Use ``--verbose`` for
per-step messages; ``--log-every N`` to print summaries every N claims.
"""

from __future__ import annotations

import argparse
import csv
import logging
import os
import sys
import time
from pathlib import Path
from typing import Any, Literal

# Running `python scripts/claim_ambiguity.py` puts `scripts/` on sys.path, not the repo root.
_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

OutputFormat = Literal["csv", "jsonl"]

from src.input_layer.semantic.lexical_polysemy import (
    OLLAMA_BASE_URL as POLYSEMY_OLLAMA_BASE_URL,
    analyze_lexical_polysemy,
    lexical_polysemy_count_to_level,
)
from src.input_layer.semantic.vagueness import analyze_vagueness, score_to_level as vagueness_score_to_level
from src.input_layer.specification.geographic_underspecification import (
    GeographicConfig,
    GeographicUnderspecificationScorer,
    load_jsonl,
    save_jsonl,
    score_to_level as geo_underspec_level,
)
from src.input_layer.specification.temporal_underspecification import (
    TemporalConfig,
    TemporalUnderspecificationScorer,
    score_to_level as temporal_underspec_level,
)

logger = logging.getLogger(__name__)


def _claim_preview(claim: str, max_len: int = 72) -> str:
    c = claim.replace("\n", " ").strip()
    if len(c) <= max_len:
        return c
    return c[: max_len - 3] + "..."


def _progress_pct(i: int, n: int) -> float:
    return 100.0 * i / n if n else 0.0


CSV_CORE_FIELDS = (
    "claim",
    "veracity",
    "polysemy",
    "vagueness",
    "temporal_underspecification",
    "geo_underspecification",
)
CSV_OPTIONAL_FIELDS = ("label", "dataset", "split")
CSV_FIELDNAMES = CSV_CORE_FIELDS + CSV_OPTIONAL_FIELDS


def save_csv(path: Path, rows: list[dict[str, str | float | int | bool]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CSV_FIELDNAMES, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def _compact_lexical_row(lp: dict[str, Any], *, include_full_terms: bool) -> dict[str, Any]:
    md = lp.get("method_metadata") or {}
    n_amb = int(md.get("num_ambiguous_terms", 0))
    out: dict[str, Any] = {
        "lexical_polysemy_score": float(lp.get("claim_level_score", 0.0)),
        "lexical_polysemy_level": lexical_polysemy_count_to_level(n_amb),
        "lexical_num_ambiguous_terms": n_amb,
        "lexical_num_candidate_terms": int(md.get("num_candidate_terms", 0)),
        "lexical_num_claim_words": int(md.get("num_claim_words", 0)),
        "lexical_llm_ok": bool(md.get("llm_ok", False)),
        "lexical_elapsed_ms": int(md.get("elapsed_ms", 0)),
    }
    if include_full_terms:
        out["lexical_ambiguous_terms"] = lp.get("ambiguous_terms", [])
    return out


def _compact_vagueness_row(v: dict[str, Any]) -> dict[str, Any]:
    score = float(v.get("score", 0.0))
    return {
        "vagueness_score": score,
        "vagueness_level": vagueness_score_to_level(score),
        "vagueness_num_terms": int(v.get("num_vague_terms", 0)),
        "vagueness_num_words": int(v.get("num_words", 0)),
        "vagueness_density_per_100_words": float(v.get("density_per_100_words", 0.0)),
        "vagueness_terms": v.get("vague_terms", []),
        "vagueness_category_counts": v.get("category_counts", {}),
    }


def run(
    *,
    input_path: Path,
    output_path: Path,
    output_format: OutputFormat,
    use_llm_spec: bool,
    temporal_model: str,
    geographic_model: str,
    polysemy_model: str,
    polysemy_base_url: str,
    lexicon_path: Path | None,
    full_lexical_terms: bool,
    verbose: bool,
    log_every: int,
) -> None:
    records = load_jsonl(input_path)
    n = len(records)
    out_resolved = output_path.resolve()
    inp_resolved = input_path.resolve()

    logger.info("%s", "=" * 72)
    logger.info("Claim ambiguity — starting")
    logger.info("  Input:   %s", inp_resolved)
    logger.info("  Output:  %s  (format=%s)", out_resolved, output_format)
    logger.info("  Claims:  %d", n)
    logger.info(
        "  Spec LLM: %s  |  temporal model=%s  |  geo model=%s",
        "on" if use_llm_spec else "off (heuristics)",
        temporal_model,
        geographic_model,
    )
    logger.info("  Polysemy: model=%s  base_url=%s", polysemy_model, polysemy_base_url)
    logger.info(
        "  Progress: summary every %d claim(s)%s",
        max(1, log_every),
        "  |  step-by-step: use --verbose" if not verbose else "  |  step-by-step: ON (--verbose)",
    )
    logger.info("%s", "=" * 72)

    temporal_scorer = TemporalUnderspecificationScorer(
        TemporalConfig(
            use_llm_judge=use_llm_spec,
            ollama_model=temporal_model,
        )
    )
    geo_scorer = GeographicUnderspecificationScorer(
        GeographicConfig(
            use_llm_judge=use_llm_spec,
            ollama_model=geographic_model,
        )
    )

    lexicon_arg = str(lexicon_path) if lexicon_path is not None else None
    jsonl_rows: list[dict[str, Any]] = []
    csv_rows: list[dict[str, str | float | int | bool]] = []

    t_run0 = time.perf_counter()
    every = max(1, log_every)

    for i, record in enumerate(records, start=1):
        claim = str(record.get("claim", ""))
        pct = _progress_pct(i - 1, n)
        if verbose:
            logger.info(
                "[%d/%d] %.1f%% — temporal underspecification | %s",
                i,
                n,
                pct,
                _claim_preview(claim),
            )
        t = temporal_scorer.analyze(claim)
        if verbose:
            logger.info("[%d/%d] %.1f%% — geographic underspecification", i, n, pct)
        g = geo_scorer.analyze(claim)
        if verbose:
            logger.info("[%d/%d] %.1f%% — vagueness (lexicon)", i, n, pct)
        v = analyze_vagueness(claim, lexicon_path=lexicon_arg)
        if verbose:
            logger.info("[%d/%d] %.1f%% — lexical polysemy (Ollama)", i, n, pct)
        lp = analyze_lexical_polysemy(
            claim,
            ollama_base_url=polysemy_base_url,
            ollama_model=polysemy_model,
        )
        lex_compact = _compact_lexical_row(lp, include_full_terms=full_lexical_terms)
        vague_compact = _compact_vagueness_row(v)

        if output_format == "csv":
            poly = float(lex_compact["lexical_polysemy_score"])
            vag = float(vague_compact["vagueness_score"])
            ver = record.get("veracity")
            csv_row: dict[str, str | float | int | bool] = {
                "claim": claim,
                "veracity": "" if ver is None else ver,
                "polysemy": poly,
                "vagueness": vag,
                "temporal_underspecification": float(t.temporal_underspecification),
                "geo_underspecification": float(g.geographic_underspecification),
            }
            for key in CSV_OPTIONAL_FIELDS:
                val = record.get(key)
                csv_row[key] = "" if val is None else val
            csv_rows.append(csv_row)
        else:
            row: dict[str, Any] = {
                **record,
                "time_dependence": t.time_dependence,
                "temporal_specification": t.temporal_specification,
                "temporal_underspecification": t.temporal_underspecification,
                "temporal_level": temporal_underspec_level(t.temporal_underspecification),
                "temporal_anchor_type": t.anchor_type,
                "temporal_used_llm": t.used_llm,
                "geo_dependence": g.geo_dependence,
                "geographic_specification": g.geographic_specification,
                "geographic_underspecification": g.geographic_underspecification,
                "geographic_level": geo_underspec_level(g.geographic_underspecification),
                "geographic_anchor_type": g.anchor_type,
                "geographic_used_llm": g.used_llm,
                **vague_compact,
                **lex_compact,
            }
            jsonl_rows.append(row)

        pct_done = _progress_pct(i, n)
        if i % every == 0 or i == n or (i == 1 and every > 1):
            poly = float(lex_compact["lexical_polysemy_score"])
            vag = float(vague_compact["vagueness_score"])
            logger.info(
                "[%d/%d] %.1f%% done | t_under=%.3f g_under=%.3f vague=%.3f poly=%.3f | %s",
                i,
                n,
                pct_done,
                float(t.temporal_underspecification),
                float(g.geographic_underspecification),
                vag,
                poly,
                _claim_preview(claim),
            )

    elapsed = time.perf_counter() - t_run0
    logger.info("%s", "=" * 72)
    if output_format == "csv":
        save_csv(output_path, csv_rows)
        logger.info("Finished %d claims in %.1f s", len(csv_rows), elapsed)
        logger.info("Results file: %s", out_resolved)
    else:
        save_jsonl(output_path, jsonl_rows)
        logger.info("Finished %d claims in %.1f s", len(jsonl_rows), elapsed)
        logger.info("Results file: %s", out_resolved)
    logger.info("%s", "=" * 72)


def main() -> None:
    default_input = _REPO_ROOT.joinpath("data", "fever_claims_slice_300.jsonl")
    default_output = _REPO_ROOT.joinpath("data", "fever_claims_slice_300_claim_ambiguity.csv")

    parser = argparse.ArgumentParser(
        description="Score claims with temporal/geo underspecification, vagueness, and lexical polysemy."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=default_input,
        help="Input JSONL (must include a `claim` field per line).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=default_output,
        help="Output path (.csv or .jsonl; see --format).",
    )
    parser.add_argument(
        "--format",
        type=str,
        choices=("csv", "jsonl"),
        default=None,
        help="Output format (default: from file suffix, else csv).",
    )
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--use-llm",
        dest="use_llm",
        action="store_true",
        help="Enable Ollama judges for temporal + geographic specification (default).",
    )
    group.add_argument(
        "--no-llm",
        dest="use_llm",
        action="store_false",
        help="Heuristic-only temporal and geographic scores.",
    )
    parser.set_defaults(use_llm=True)
    parser.add_argument(
        "--temporal-model",
        type=str,
        default=os.environ.get("OLLAMA_MODEL", "llama3.1:8b"),
        help="Ollama model for temporal underspecification judge.",
    )
    parser.add_argument(
        "--geographic-model",
        type=str,
        default=os.environ.get("OLLAMA_MODEL", "llama3.1:8b"),
        help="Ollama model for geographic underspecification judge.",
    )
    parser.add_argument(
        "--polysemy-model",
        type=str,
        default=os.environ.get("OLLAMA_POLYSEMY_MODEL", "llama3.1:8b"),
        help="Ollama model for lexical polysemy (separate from specification default).",
    )
    parser.add_argument(
        "--polysemy-base-url",
        type=str,
        default=os.environ.get("OLLAMA_BASE_URL", POLYSEMY_OLLAMA_BASE_URL),
        help="Ollama base URL for polysemy calls.",
    )
    parser.add_argument(
        "--lexicon",
        type=Path,
        default=None,
        help="Optional path to vague_lexicon.json (defaults to bundled lexicon next to vagueness.py).",
    )
    parser.add_argument(
        "--full-lexical",
        action="store_true",
        help="Include full `lexical_ambiguous_terms` list per row (large JSON).",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Log each scoring step (temporal, geo, vagueness, polysemy) per claim.",
    )
    parser.add_argument(
        "--log-every",
        type=int,
        default=1,
        metavar="N",
        help="Print progress summary every N completed claims (default: 1).",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(levelname)s: %(message)s",
    )

    inp = args.input if args.input.is_absolute() else _REPO_ROOT.joinpath(args.input)
    out = args.output if args.output.is_absolute() else _REPO_ROOT.joinpath(args.output)

    if not inp.exists():
        raise SystemExit(f"Input not found: {inp}")

    lexicon: Path | None = args.lexicon
    if lexicon is not None and not lexicon.is_absolute():
        lexicon = _REPO_ROOT.joinpath(lexicon)

    if args.format is not None:
        fmt: OutputFormat = "csv" if args.format == "csv" else "jsonl"
    else:
        suf = out.suffix.lower()
        fmt = "jsonl" if suf == ".jsonl" else "csv"

    if args.log_every < 1:
        raise SystemExit("--log-every must be >= 1")

    run(
        input_path=inp,
        output_path=out,
        output_format=fmt,
        use_llm_spec=args.use_llm,
        temporal_model=args.temporal_model,
        geographic_model=args.geographic_model,
        polysemy_model=args.polysemy_model,
        polysemy_base_url=str(args.polysemy_base_url).rstrip("/"),
        lexicon_path=lexicon,
        full_lexical_terms=args.full_lexical,
        verbose=args.verbose,
        log_every=args.log_every,
    )


if __name__ == "__main__":
    main()
