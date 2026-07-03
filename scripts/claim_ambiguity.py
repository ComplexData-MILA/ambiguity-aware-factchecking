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

For large runs, the CSV path is written incrementally so work is not lost on a
restart. ``--save-every N`` controls checkpoint frequency in the same output
file, and ``--reuse-from old.csv`` can seed a new larger sample from an older
smaller sample without recomputing overlapping claims. ``--repair-output`` can
patch an existing CSV by rerunning only selected claims and selected fields.

Logs: startup banner (paths, models), per-claim progress with ``[i/n]`` and
percentage, and a final line with the results path. Use ``--verbose`` for
per-step messages; ``--log-every N`` to print summaries every N claims.
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import os
import random
import sys
import threading
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path
from typing import Any, Literal, TextIO

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

OutputFormat = Literal["csv", "jsonl"]
SampleStrategy = Literal["nested", "random"]
ScoreField = Literal["temporal", "geo", "vagueness", "polysemy"]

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
ALL_SCORE_FIELDS: tuple[ScoreField, ...] = ("temporal", "geo", "vagueness", "polysemy")


def save_csv(path: Path, rows: list[dict[str, str | float | int | bool]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CSV_FIELDNAMES, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def _read_csv_rows(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open(encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        fieldnames = list(reader.fieldnames or CSV_FIELDNAMES)
        rows = [dict(row) for row in reader]
    return fieldnames, rows


def _write_csv_rows_atomic(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.name}.tmp")
    with tmp_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
        _sync_file(f)
    tmp_path.replace(path)


def _read_jsonl_rows(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not path.exists():
        return rows
    with path.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            rows.append(json.loads(line))
    return rows


def _write_jsonl_rows_atomic(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.name}.tmp")
    with tmp_path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=True) + "\n")
        _sync_file(f)
    tmp_path.replace(path)


def _load_done_claims(path: Path) -> set[str]:
    """Return the set of claim strings already written to an existing CSV."""
    if not path.exists():
        return set()
    done: set[str] = set()
    with path.open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            if row.get("claim"):
                done.add(row["claim"])
    return done


def _count_csv_data_rows(path: Path) -> int:
    if not path.exists():
        return 0
    with path.open(encoding="utf-8", newline="") as f:
        return sum(1 for _ in csv.DictReader(f))


def _iter_csv_rows(path: Path):
    with path.open(encoding="utf-8", newline="") as f:
        yield from csv.DictReader(f)


def _load_claims_from_file(path: Path) -> list[str]:
    suffix = path.suffix.lower()
    claims: list[str] = []

    if suffix == ".csv":
        _, rows = _read_csv_rows(path)
        for row in rows:
            claim = str(row.get("claim", "")).strip()
            if claim:
                claims.append(claim)
        return claims

    if suffix == ".jsonl":
        with path.open(encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                obj = json.loads(line)
                claim = str(obj.get("claim", "")).strip()
                if claim:
                    claims.append(claim)
        return claims

    with path.open(encoding="utf-8") as f:
        for line in f:
            claim = line.strip()
            if claim:
                claims.append(claim)
    return claims


def _load_row_numbers_from_file(path: Path) -> list[int]:
    suffix = path.suffix.lower()
    row_numbers: list[int] = []

    if suffix == ".csv":
        _, rows = _read_csv_rows(path)
        for row in rows:
            value = row.get("row_number") or row.get("row") or next(iter(row.values()), "")
            if str(value).strip():
                row_numbers.append(int(str(value).strip()))
        return row_numbers

    if suffix == ".jsonl":
        for row in _read_jsonl_rows(path):
            value = row.get("row_number", row.get("row"))
            if value is not None and str(value).strip():
                row_numbers.append(int(str(value).strip()))
        return row_numbers

    with path.open(encoding="utf-8") as f:
        for line in f:
            value = line.strip()
            if value:
                row_numbers.append(int(value))
    return row_numbers


def _sync_file(f: TextIO) -> None:
    f.flush()
    os.fsync(f.fileno())


def _parse_row_number(value: Any) -> int | None:
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    try:
        row_number = int(text)
    except ValueError:
        return None
    return row_number if row_number >= 1 else None


def _open_csv_writer(path: Path, append: bool):
    """Open *path* for incremental CSV writing; return (file, DictWriter)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    existing_size = path.stat().st_size if path.exists() else 0
    mode = "a" if append else "w"
    f = path.open(mode, encoding="utf-8", newline="")
    w = csv.DictWriter(f, fieldnames=CSV_FIELDNAMES, extrasaction="ignore")
    if not append or existing_size == 0:
        w.writeheader()
        _sync_file(f)
    return f, w


def _seed_output_from_reuse_csv(
    *,
    output_path: Path,
    reuse_paths: list[Path],
    target_claims: set[str],
    save_every: int,
) -> int:
    remaining = target_claims - _load_done_claims(output_path)
    if not remaining:
        return 0

    copied = 0
    rows_since_sync = 0
    csv_file: TextIO | None = None
    csv_writer = None

    try:
        for reuse_path in reuse_paths:
            if reuse_path.resolve() == output_path.resolve():
                logger.info("Reuse file matches output path; treating it as normal resume: %s", reuse_path)
                continue

            for row in _iter_csv_rows(reuse_path):
                claim = str(row.get("claim", ""))
                if claim not in remaining:
                    continue

                if csv_file is None or csv_writer is None:
                    csv_file, csv_writer = _open_csv_writer(output_path, append=output_path.exists())

                csv_writer.writerow({field: row.get(field, "") for field in CSV_FIELDNAMES})
                remaining.remove(claim)
                copied += 1
                rows_since_sync += 1
                if rows_since_sync >= save_every:
                    _sync_file(csv_file)
                    rows_since_sync = 0

            if not remaining:
                break

        if csv_file is not None:
            _sync_file(csv_file)
    finally:
        if csv_file is not None:
            csv_file.close()

    return copied


def _select_records(
    all_records: list[dict[str, Any]],
    *,
    sample: int | None,
    seed: int | None,
    sample_strategy: SampleStrategy,
) -> list[dict[str, Any]]:
    if sample is None or sample >= len(all_records):
        return all_records

    rng = random.Random(seed)
    if sample_strategy == "random":
        return rng.sample(all_records, sample)

    indices = list(range(len(all_records)))
    rng.shuffle(indices)
    return [all_records[i] for i in indices[:sample]]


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
        "lexical_llm_attempts": int(md.get("llm_attempts", 1)),
        "lexical_llm_recovered_after_retry": bool(md.get("llm_recovered_after_retry", False)),
        "lexical_llm_json_repair_applied": bool(md.get("llm_json_repair_applied", False)),
        "lexical_llm_json_repair_kind": md.get("llm_json_repair_kind"),
        "lexical_llm_failure_stage": md.get("llm_failure_stage"),
        "lexical_llm_failure_error": md.get("llm_failure_error"),
        "lexical_llm_response_preview": md.get("llm_response_preview"),
        "lexical_llm_content_preview": md.get("llm_content_preview"),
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


def _normalize_score_fields(fields: list[str] | tuple[str, ...] | None) -> set[ScoreField]:
    if not fields:
        return set(ALL_SCORE_FIELDS)
    return {field for field in fields if field in ALL_SCORE_FIELDS}


def _default_invalid_log_path(output_path: Path) -> Path:
    return output_path.with_name(f"{output_path.stem}_invalid_claims.jsonl")


def _invalid_fields_for_scored(scored: dict[str, Any], *, use_llm_spec: bool) -> set[ScoreField]:
    invalid_fields: set[ScoreField] = set()
    lex_compact = scored.get("lex_compact")
    if lex_compact is not None and not bool(lex_compact.get("lexical_llm_ok", True)):
        invalid_fields.add("polysemy")
    if use_llm_spec:
        temporal = scored.get("temporal")
        if (
            temporal is not None
            and int(getattr(temporal, "num_words", 0)) >= 5
            and not bool(getattr(temporal, "used_llm", False))
        ):
            invalid_fields.add("temporal")
        geo = scored.get("geo")
        if (
            geo is not None
            and int(getattr(geo, "num_words", 0)) >= 5
            and not bool(getattr(geo, "used_llm", False))
        ):
            invalid_fields.add("geo")
    return invalid_fields


def _append_invalid_log_entry(
    invalid_log_file: TextIO,
    *,
    claim: str,
    row_number: int | None,
    invalid_fields: set[ScoreField],
    field_details: dict[str, Any] | None = None,
) -> None:
    row: dict[str, Any] = {
        "claim": claim,
        "invalid_fields": sorted(invalid_fields),
    }
    if row_number is not None:
        row["row_number"] = row_number
    if field_details:
        row["field_details"] = field_details
    invalid_log_file.write(json.dumps(row, ensure_ascii=True) + "\n")
    _sync_file(invalid_log_file)


def _invalid_details_for_scored(scored: dict[str, Any], *, use_llm_spec: bool) -> dict[str, Any]:
    details: dict[str, Any] = {}

    lex_compact = scored.get("lex_compact")
    if lex_compact is not None and not bool(lex_compact.get("lexical_llm_ok", True)):
        lex_details = {
            "attempts": int(lex_compact.get("lexical_llm_attempts", 1)),
            "recovered_after_retry": bool(lex_compact.get("lexical_llm_recovered_after_retry", False)),
        }
        if lex_compact.get("lexical_llm_json_repair_applied"):
            lex_details["json_repair_applied"] = True
            if lex_compact.get("lexical_llm_json_repair_kind"):
                lex_details["json_repair_kind"] = lex_compact.get("lexical_llm_json_repair_kind")
        if lex_compact.get("lexical_llm_failure_stage"):
            lex_details["failure_stage"] = lex_compact.get("lexical_llm_failure_stage")
        if lex_compact.get("lexical_llm_failure_error"):
            lex_details["failure_error"] = lex_compact.get("lexical_llm_failure_error")
        if lex_compact.get("lexical_llm_content_preview"):
            lex_details["content_preview"] = lex_compact.get("lexical_llm_content_preview")
        if lex_compact.get("lexical_llm_response_preview"):
            lex_details["response_preview"] = lex_compact.get("lexical_llm_response_preview")
        details["polysemy"] = lex_details

    if use_llm_spec:
        temporal = scored.get("temporal")
        if (
            temporal is not None
            and int(getattr(temporal, "num_words", 0)) >= 5
            and not bool(getattr(temporal, "used_llm", False))
        ):
            details["temporal"] = {"used_llm": False}
        geo = scored.get("geo")
        if (
            geo is not None
            and int(getattr(geo, "num_words", 0)) >= 5
            and not bool(getattr(geo, "used_llm", False))
        ):
            details["geo"] = {"used_llm": False}

    return details


def _load_invalid_targets_from_log(path: Path, *, rerun_fields: set[ScoreField]) -> tuple[list[str], list[int]]:
    claims: list[str] = []
    row_numbers: list[int] = []
    seen: set[str] = set()
    seen_row_numbers: set[int] = set()
    for row in _read_jsonl_rows(path):
        claim = str(row.get("claim", "")).strip()
        invalid_fields = {str(field) for field in row.get("invalid_fields", []) if field in ALL_SCORE_FIELDS}
        if rerun_fields and invalid_fields and not (rerun_fields & invalid_fields):
            continue
        row_number = _parse_row_number(row.get("row_number", row.get("row")))
        if row_number is not None and row_number not in seen_row_numbers:
            row_numbers.append(row_number)
            seen_row_numbers.add(row_number)
            continue
        if not claim:
            continue
        if claim not in seen:
            claims.append(claim)
            seen.add(claim)
    return claims, row_numbers


def _update_invalid_log(
    path: Path,
    *,
    repaired_claims: set[str],
    repaired_row_numbers: set[int],
    repaired_fields: set[ScoreField],
    new_invalid_rows: list[dict[str, Any]] | None = None,
) -> None:
    existing_by_key: dict[tuple[str, str | int], dict[str, Any]] = {}
    ordered_keys: list[tuple[str, str | int]] = []

    if path.exists():
        for row in _read_jsonl_rows(path):
            claim = str(row.get("claim", "")).strip()
            invalid_fields = {str(field) for field in row.get("invalid_fields", []) if field in ALL_SCORE_FIELDS}
            row_number = _parse_row_number(row.get("row_number", row.get("row")))
            if row_number is not None:
                is_repaired_target = row_number in repaired_row_numbers
                key: tuple[str, str | int] | None = ("row_number", row_number)
            elif claim:
                is_repaired_target = claim in repaired_claims
                key = ("claim", claim)
            else:
                key = None
                is_repaired_target = False

            if is_repaired_target:
                invalid_fields -= repaired_fields
            if key is None or not invalid_fields:
                continue

            updated_row = dict(row)
            updated_row["claim"] = claim
            if row_number is not None:
                updated_row["row_number"] = row_number
            updated_row["invalid_fields"] = sorted(invalid_fields)
            existing_by_key[key] = updated_row
            ordered_keys.append(key)

    for row in new_invalid_rows or []:
        claim = str(row.get("claim", "")).strip()
        row_number = _parse_row_number(row.get("row_number", row.get("row")))
        invalid_fields = {str(field) for field in row.get("invalid_fields", []) if field in ALL_SCORE_FIELDS}
        if row_number is not None:
            key = ("row_number", row_number)
        elif claim:
            key = ("claim", claim)
        else:
            continue
        if not invalid_fields:
            continue

        if key in existing_by_key:
            merged_row = existing_by_key[key]
            merged_fields = {str(field) for field in merged_row.get("invalid_fields", []) if field in ALL_SCORE_FIELDS}
            merged_fields.update(invalid_fields)
            merged_row["invalid_fields"] = sorted(merged_fields)

            existing_details = merged_row.get("field_details")
            merged_details = dict(existing_details) if isinstance(existing_details, dict) else {}
            new_details = row.get("field_details")
            if isinstance(new_details, dict):
                merged_details.update(new_details)
            if merged_details:
                merged_row["field_details"] = merged_details
            continue

        new_row = dict(row)
        new_row["claim"] = claim
        if row_number is not None:
            new_row["row_number"] = row_number
        new_row["invalid_fields"] = sorted(invalid_fields)
        existing_by_key[key] = new_row
        ordered_keys.append(key)

    updated_rows = [existing_by_key[key] for key in ordered_keys if key in existing_by_key]
    if updated_rows:
        _write_jsonl_rows_atomic(path, updated_rows)
    elif path.exists():
        path.unlink()


def _score_claim_record(
    record: dict[str, Any],
    *,
    score_fields: set[ScoreField],
    temporal_scorer: TemporalUnderspecificationScorer | None,
    geo_scorer: GeographicUnderspecificationScorer | None,
    lexicon_arg: str | None,
    polysemy_base_url: str,
    polysemy_model: str,
    polysemy_timeout_s: float,
    polysemy_max_attempts: int,
    polysemy_retry_backoff_s: float,
    full_lexical_terms: bool,
    verbose: bool,
) -> dict[str, Any]:
    claim = str(record.get("claim", ""))
    if verbose:
        logger.info("Scoring claim | %s", _claim_preview(claim))

    scored: dict[str, Any] = {
        "record": record,
        "claim": claim,
    }
    if "temporal" in score_fields:
        assert temporal_scorer is not None
        scored["temporal"] = temporal_scorer.analyze(claim)
    if "geo" in score_fields:
        assert geo_scorer is not None
        scored["geo"] = geo_scorer.analyze(claim)
    if "vagueness" in score_fields:
        scored["vague_compact"] = _compact_vagueness_row(analyze_vagueness(claim, lexicon_path=lexicon_arg))
    if "polysemy" in score_fields:
        lp = analyze_lexical_polysemy(
            claim,
            ollama_base_url=polysemy_base_url,
            ollama_model=polysemy_model,
            llm_chat_timeout_s=polysemy_timeout_s,
            llm_chat_max_attempts=polysemy_max_attempts,
            llm_chat_retry_backoff_s=polysemy_retry_backoff_s,
        )
        scored["lex_compact"] = _compact_lexical_row(lp, include_full_terms=full_lexical_terms)
    return scored


def _make_csv_row(
    scored: dict[str, Any],
    existing_row: dict[str, Any] | None = None,
) -> dict[str, str | float | int | bool]:
    record = scored["record"]
    row: dict[str, str | float | int | bool] = (
        dict(existing_row) if existing_row is not None else {field: "" for field in CSV_FIELDNAMES}
    )

    row["claim"] = scored["claim"]
    if existing_row is None:
        ver = record.get("veracity")
        row["veracity"] = "" if ver is None else ver
        for key in CSV_OPTIONAL_FIELDS:
            val = record.get(key)
            row[key] = "" if val is None else val

    if "lex_compact" in scored:
        row["polysemy"] = float(scored["lex_compact"]["lexical_polysemy_score"])
    if "vague_compact" in scored:
        row["vagueness"] = float(scored["vague_compact"]["vagueness_score"])
    if "temporal" in scored:
        row["temporal_underspecification"] = float(scored["temporal"].temporal_underspecification)
    if "geo" in scored:
        row["geo_underspecification"] = float(scored["geo"].geographic_underspecification)
    return row


def _make_jsonl_row(scored: dict[str, Any]) -> dict[str, Any]:
    record = scored["record"]
    t = scored["temporal"]
    g = scored["geo"]
    return {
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
        **scored["vague_compact"],
        **scored["lex_compact"],
    }


def _score_summary(scored: dict[str, Any]) -> str:
    parts: list[str] = []
    if "temporal" in scored:
        parts.append(f"t_under={float(scored['temporal'].temporal_underspecification):.3f}")
    if "geo" in scored:
        parts.append(f"g_under={float(scored['geo'].geographic_underspecification):.3f}")
    if "vague_compact" in scored:
        parts.append(f"vague={float(scored['vague_compact']['vagueness_score']):.3f}")
    if "lex_compact" in scored:
        parts.append(f"poly={float(scored['lex_compact']['lexical_polysemy_score']):.3f}")
    return " ".join(parts) if parts else "no fields scored"


def _iter_scored_records(
    *,
    records: list[dict[str, Any]],
    score_fields: set[ScoreField],
    use_llm_spec: bool,
    temporal_model: str,
    geographic_model: str,
    polysemy_model: str,
    polysemy_base_url: str,
    polysemy_timeout_s: float,
    polysemy_max_attempts: int,
    polysemy_retry_backoff_s: float,
    lexicon_arg: str | None,
    full_lexical_terms: bool,
    verbose: bool,
    jobs: int,
):
    temporal_scorer = None
    geo_scorer = None
    if jobs == 1:
        if "temporal" in score_fields:
            temporal_scorer = TemporalUnderspecificationScorer(
                TemporalConfig(
                    use_llm_judge=use_llm_spec,
                    ollama_model=temporal_model,
                )
            )
        if "geo" in score_fields:
            geo_scorer = GeographicUnderspecificationScorer(
                GeographicConfig(
                    use_llm_judge=use_llm_spec,
                    ollama_model=geographic_model,
                )
            )
        for record in records:
            yield _score_claim_record(
                record,
                score_fields=score_fields,
                temporal_scorer=temporal_scorer,
                geo_scorer=geo_scorer,
                lexicon_arg=lexicon_arg,
                polysemy_base_url=polysemy_base_url,
                polysemy_model=polysemy_model,
                polysemy_timeout_s=polysemy_timeout_s,
                polysemy_max_attempts=polysemy_max_attempts,
                polysemy_retry_backoff_s=polysemy_retry_backoff_s,
                full_lexical_terms=full_lexical_terms,
                verbose=verbose,
            )
        return

    worker_state = threading.local()

    def _worker(record: dict[str, Any]) -> dict[str, Any]:
        if "temporal" in score_fields and not hasattr(worker_state, "temporal_scorer"):
            worker_state.temporal_scorer = TemporalUnderspecificationScorer(
                TemporalConfig(
                    use_llm_judge=use_llm_spec,
                    ollama_model=temporal_model,
                )
            )
        if "geo" in score_fields and not hasattr(worker_state, "geo_scorer"):
            worker_state.geo_scorer = GeographicUnderspecificationScorer(
                GeographicConfig(
                    use_llm_judge=use_llm_spec,
                    ollama_model=geographic_model,
                )
            )
        return _score_claim_record(
            record,
            score_fields=score_fields,
            temporal_scorer=getattr(worker_state, "temporal_scorer", None),
            geo_scorer=getattr(worker_state, "geo_scorer", None),
            lexicon_arg=lexicon_arg,
            polysemy_base_url=polysemy_base_url,
            polysemy_model=polysemy_model,
            polysemy_timeout_s=polysemy_timeout_s,
            polysemy_max_attempts=polysemy_max_attempts,
            polysemy_retry_backoff_s=polysemy_retry_backoff_s,
            full_lexical_terms=full_lexical_terms,
            verbose=verbose,
        )

    max_pending = max(jobs * 2, jobs)
    record_iter = iter(records)
    with ThreadPoolExecutor(max_workers=jobs) as executor:
        pending = {}
        for _ in range(min(max_pending, len(records))):
            try:
                record = next(record_iter)
            except StopIteration:
                break
            pending[executor.submit(_worker, record)] = None

        while pending:
            done, _ = wait(set(pending), return_when=FIRST_COMPLETED)
            for future in done:
                pending.pop(future, None)
                yield future.result()
                try:
                    next_record = next(record_iter)
                except StopIteration:
                    next_record = None
                if next_record is not None:
                    pending[executor.submit(_worker, next_record)] = None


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
    polysemy_timeout_s: float,
    polysemy_max_attempts: int,
    polysemy_retry_backoff_s: float,
    lexicon_path: Path | None,
    full_lexical_terms: bool,
    verbose: bool,
    log_every: int,
    save_every: int,
    jobs: int,
    sample: int | None,
    seed: int | None,
    sample_strategy: SampleStrategy,
    reuse_from_paths: list[Path],
) -> None:
    score_fields = _normalize_score_fields(ALL_SCORE_FIELDS)
    all_records = load_jsonl(input_path)
    out_resolved = output_path.resolve()
    inp_resolved = input_path.resolve()

    records = _select_records(
        all_records,
        sample=sample,
        seed=seed,
        sample_strategy=sample_strategy,
    )
    selected_total = len(records)
    if sample is not None and sample < len(all_records):
        if sample_strategy == "nested":
            logger.info(
                "Selected %d / %d records with nested shuffled-prefix sampling (seed=%s)",
                sample,
                len(all_records),
                seed,
            )
        else:
            logger.info(
                "Sampled %d / %d records uniformly at random (seed=%s)",
                sample,
                len(all_records),
                seed,
            )

    copied_from_reuse = 0
    done_claims: set[str] = set()
    if output_format == "csv":
        if reuse_from_paths:
            copied_from_reuse = _seed_output_from_reuse_csv(
                output_path=output_path,
                reuse_paths=reuse_from_paths,
                target_claims={str(r.get("claim", "")) for r in records},
                save_every=save_every,
            )
            if copied_from_reuse:
                logger.info(
                    "Seeded %d matching claim rows into %s from reuse file(s)",
                    copied_from_reuse,
                    out_resolved,
                )

        done_claims = _load_done_claims(output_path)
        if done_claims:
            before = len(records)
            records = [r for r in records if str(r.get("claim", "")) not in done_claims]
            logger.info(
                "Resume/cache: %d target claims already available, %d remaining",
                before - len(records),
                len(records),
            )

    n = len(records)
    already_available = selected_total - n

    logger.info("%s", "=" * 72)
    logger.info("Claim ambiguity — starting")
    logger.info("  Input:   %s", inp_resolved)
    logger.info("  Output:  %s  (format=%s)", out_resolved, output_format)
    logger.info("  Claims:  %d target | %d remaining this run", selected_total, n)
    logger.info(
        "  Spec LLM: %s  |  temporal model=%s  |  geo model=%s",
        "on" if use_llm_spec else "off (heuristics)",
        temporal_model,
        geographic_model,
    )
    logger.info("  Polysemy: model=%s  base_url=%s", polysemy_model, polysemy_base_url)
    logger.info(
        "  Polysemy timeout: %.1fs  |  retries: up to %d attempt(s)  |  backoff=%.2fs",
        polysemy_timeout_s,
        polysemy_max_attempts,
        polysemy_retry_backoff_s,
    )
    if sample is not None:
        logger.info("  Sampling: strategy=%s  |  seed=%s", sample_strategy, seed)
    logger.info("  Parallelism: %d worker(s)", jobs)
    logger.info("  Saving: checkpoint every %d completed claim(s)", save_every)
    if output_format == "csv":
        logger.info("  Invalids: %s", _default_invalid_log_path(output_path).resolve())
    if reuse_from_paths:
        logger.info("  Reuse:   %d source file(s)  |  %d row(s) copied", len(reuse_from_paths), copied_from_reuse)
    logger.info(
        "  Progress: summary every %d claim(s)%s",
        max(1, log_every),
        "  |  step-by-step: use --verbose" if not verbose else "  |  step-by-step: ON (--verbose)",
    )
    logger.info("%s", "=" * 72)

    if n == 0:
        logger.info("Nothing to do — all target claims are already available in the output.")
        return

    lexicon_arg = str(lexicon_path) if lexicon_path is not None else None
    jsonl_rows: list[dict[str, Any]] = []

    # For CSV, open once and append incrementally so no progress is lost on crash.
    csv_file = None
    csv_writer = None
    invalid_log_file: TextIO | None = None
    if output_format == "csv":
        csv_file, csv_writer = _open_csv_writer(output_path, append=output_path.exists())
    existing_output_rows = _count_csv_data_rows(output_path) if output_format == "csv" else 0

    t_run0 = time.perf_counter()
    every = max(1, log_every)
    completed = 0
    rows_since_sync = 0

    try:
        for completed_idx, scored in enumerate(
            _iter_scored_records(
                records=records,
                score_fields=score_fields,
                use_llm_spec=use_llm_spec,
                temporal_model=temporal_model,
                geographic_model=geographic_model,
                polysemy_model=polysemy_model,
                polysemy_base_url=polysemy_base_url,
                polysemy_timeout_s=polysemy_timeout_s,
                polysemy_max_attempts=polysemy_max_attempts,
                polysemy_retry_backoff_s=polysemy_retry_backoff_s,
                lexicon_arg=lexicon_arg,
                full_lexical_terms=full_lexical_terms,
                verbose=verbose,
                jobs=jobs,
            ),
            start=1,
        ):
            claim = scored["claim"]

            if output_format == "csv":
                assert csv_writer is not None
                csv_writer.writerow(_make_csv_row(scored))
                assert csv_file is not None
                rows_since_sync += 1
                if rows_since_sync >= save_every:
                    _sync_file(csv_file)
                    rows_since_sync = 0

                invalid_fields = _invalid_fields_for_scored(scored, use_llm_spec=use_llm_spec)
                if invalid_fields:
                    invalid_details = _invalid_details_for_scored(scored, use_llm_spec=use_llm_spec)
                    if invalid_log_file is None:
                        invalid_log_path = _default_invalid_log_path(output_path)
                        invalid_log_path.parent.mkdir(parents=True, exist_ok=True)
                        invalid_log_file = invalid_log_path.open("a", encoding="utf-8")
                    _append_invalid_log_entry(
                        invalid_log_file,
                        claim=claim,
                        row_number=existing_output_rows + completed_idx,
                        invalid_fields=invalid_fields,
                        field_details=invalid_details,
                    )
            else:
                jsonl_rows.append(_make_jsonl_row(scored))

            completed += 1
            pct_done = _progress_pct(completed_idx, n)
            if completed_idx % every == 0 or completed_idx == n or (completed_idx == 1 and every > 1):
                logger.info(
                    "[%d/%d] %.1f%% done | %s | %s",
                    completed_idx,
                    n,
                    pct_done,
                    _score_summary(scored),
                    _claim_preview(claim),
                )
    finally:
        if invalid_log_file is not None:
            invalid_log_file.close()
        if csv_file is not None:
            _sync_file(csv_file)
            csv_file.close()

    elapsed = time.perf_counter() - t_run0
    logger.info("%s", "=" * 72)
    if output_format == "csv":
        logger.info("Finished %d newly computed claims in %.1f s", completed, elapsed)
        logger.info("Target coverage in output: %d / %d claims", already_available + completed, selected_total)
        logger.info("Results file: %s", out_resolved)
    else:
        save_jsonl(output_path, jsonl_rows)
        logger.info("Finished %d claims in %.1f s", len(jsonl_rows), elapsed)
        logger.info("Results file: %s", out_resolved)
    logger.info("%s", "=" * 72)


def repair_csv_output(
    *,
    output_path: Path,
    use_llm_spec: bool,
    temporal_model: str,
    geographic_model: str,
    polysemy_model: str,
    polysemy_base_url: str,
    polysemy_timeout_s: float,
    polysemy_max_attempts: int,
    polysemy_retry_backoff_s: float,
    lexicon_path: Path | None,
    full_lexical_terms: bool,
    verbose: bool,
    log_every: int,
    jobs: int,
    repair_invalid: bool,
    invalid_log_path: Path,
    rerun_fields: list[str] | None,
    selected_claims: list[str],
    selected_row_numbers: list[int],
) -> None:
    out_resolved = output_path.resolve()
    score_fields = _normalize_score_fields(rerun_fields)
    if not score_fields:
        raise SystemExit("No valid fields selected for repair.")
    if not output_path.exists():
        raise SystemExit(f"Output CSV not found for repair: {output_path}")

    fieldnames, existing_rows = _read_csv_rows(output_path)
    if "claim" not in fieldnames:
        raise SystemExit(f"Output CSV has no `claim` column: {output_path}")

    claims_filter = {claim for claim in selected_claims if claim}
    row_numbers_filter = {row_number for row_number in selected_row_numbers if row_number >= 1}
    if repair_invalid:
        if not invalid_log_path.exists():
            raise SystemExit(f"Invalid-case log not found: {invalid_log_path}")
        invalid_claims, invalid_row_numbers = _load_invalid_targets_from_log(
            invalid_log_path,
            rerun_fields=score_fields,
        )
        claims_filter.update(invalid_claims)
        row_numbers_filter.update(invalid_row_numbers)

    if row_numbers_filter:
        missing_rows = sorted(row_number for row_number in row_numbers_filter if row_number > len(existing_rows))
        if missing_rows:
            logger.warning("%d requested row number(s) were not found in the output CSV", len(missing_rows))
            for row_number in missing_rows[:5]:
                logger.warning("Missing row number: %d", row_number)
            if len(missing_rows) > 5:
                logger.warning("... and %d more missing row number(s)", len(missing_rows) - 5)

    has_filters = bool(claims_filter or row_numbers_filter)
    target_rows: list[dict[str, Any]] = []
    target_row_numbers_found: set[int] = set()
    for idx, row in enumerate(existing_rows, start=1):
        if not has_filters or str(row.get("claim", "")) in claims_filter or idx in row_numbers_filter:
            target_rows.append({"_output_row_number": idx, **row})
            target_row_numbers_found.add(idx)
    target_claims_found = {str(row.get("claim", "")) for row in target_rows if row.get("claim")}

    if claims_filter:
        missing = sorted(claims_filter - target_claims_found)
        if missing:
            logger.warning("%d requested claim(s) were not found in the output CSV", len(missing))
            for claim in missing[:5]:
                logger.warning("Missing claim: %s", _claim_preview(claim))
            if len(missing) > 5:
                logger.warning("... and %d more missing claim(s)", len(missing) - 5)

    if not target_rows:
        logger.info("No matching rows selected for repair.")
        return

    logger.info("%s", "=" * 72)
    logger.info("Claim ambiguity — repair mode")
    logger.info("  Output:   %s", out_resolved)
    logger.info("  Rows:     %d selected for patching", len(target_rows))
    logger.info("  Fields:   %s", ", ".join(sorted(score_fields)))
    logger.info("  Workers:  %d", jobs)
    logger.info(
        "  Polysemy timeout: %.1fs  |  retries: up to %d attempt(s)  |  backoff=%.2fs",
        polysemy_timeout_s,
        polysemy_max_attempts,
        polysemy_retry_backoff_s,
    )
    logger.info("  Progress: summary every %d claim(s)%s", max(1, log_every), "  |  step-by-step: ON (--verbose)" if verbose else "")
    logger.info("%s", "=" * 72)

    records = [
        {
            "claim": str(row.get("claim", "")),
            "veracity": row.get("veracity", ""),
            "label": row.get("label", ""),
            "dataset": row.get("dataset", ""),
            "split": row.get("split", ""),
            "_output_row_number": row.get("_output_row_number"),
        }
        for row in target_rows
    ]
    scored_by_claim: dict[str, dict[str, Any]] = {}
    scored_by_row_number: dict[int, dict[str, Any]] = {}
    repair_invalid_rows: list[dict[str, Any]] = []

    lexicon_arg = str(lexicon_path) if lexicon_path is not None else None
    every = max(1, log_every)
    t0 = time.perf_counter()
    for completed_idx, scored in enumerate(
        _iter_scored_records(
            records=records,
            score_fields=score_fields,
            use_llm_spec=use_llm_spec,
            temporal_model=temporal_model,
            geographic_model=geographic_model,
            polysemy_model=polysemy_model,
            polysemy_base_url=polysemy_base_url,
            polysemy_timeout_s=polysemy_timeout_s,
            polysemy_max_attempts=polysemy_max_attempts,
            polysemy_retry_backoff_s=polysemy_retry_backoff_s,
            lexicon_arg=lexicon_arg,
            full_lexical_terms=full_lexical_terms,
            verbose=verbose,
            jobs=jobs,
        ),
        start=1,
    ):
        claim = scored["claim"]
        row_number = _parse_row_number(scored["record"].get("_output_row_number"))
        if row_number is not None:
            scored_by_row_number[row_number] = scored
        else:
            scored_by_claim[claim] = scored

        invalid_fields = _invalid_fields_for_scored(scored, use_llm_spec=use_llm_spec)
        if invalid_fields:
            invalid_row: dict[str, Any] = {
                "claim": claim,
                "invalid_fields": sorted(invalid_fields),
            }
            if row_number is not None:
                invalid_row["row_number"] = row_number
            invalid_details = _invalid_details_for_scored(scored, use_llm_spec=use_llm_spec)
            if invalid_details:
                invalid_row["field_details"] = invalid_details
            repair_invalid_rows.append(invalid_row)

        if completed_idx % every == 0 or completed_idx == len(records) or (completed_idx == 1 and every > 1):
            logger.info(
                "[%d/%d] %.1f%% patched | %s | %s",
                completed_idx,
                len(records),
                _progress_pct(completed_idx, len(records)),
                _score_summary(scored),
                _claim_preview(claim),
            )

    updated_rows: list[dict[str, Any]] = []
    patched_rows = 0
    repaired_claims: set[str] = set()
    for idx, row in enumerate(existing_rows, start=1):
        claim = str(row.get("claim", ""))
        if idx in scored_by_row_number:
            updated_rows.append(_make_csv_row(scored_by_row_number[idx], existing_row=row))
            patched_rows += 1
            repaired_claims.add(claim)
        elif claim in scored_by_claim:
            updated_rows.append(_make_csv_row(scored_by_claim[claim], existing_row=row))
            patched_rows += 1
            repaired_claims.add(claim)
        else:
            updated_rows.append(row)

    _write_csv_rows_atomic(output_path, updated_rows, fieldnames)
    _update_invalid_log(
        invalid_log_path,
        repaired_claims=repaired_claims,
        repaired_row_numbers=target_row_numbers_found,
        repaired_fields=score_fields,
        new_invalid_rows=repair_invalid_rows,
    )
    elapsed = time.perf_counter() - t0
    logger.info("%s", "=" * 72)
    logger.info("Patched %d row(s) in %.1f s", patched_rows, elapsed)
    logger.info("Updated CSV: %s", out_resolved)
    if invalid_log_path.exists():
        logger.info("Updated invalid-case log: %s", invalid_log_path.resolve())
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
        "--polysemy-max-attempts",
        type=int,
        default=3,
        metavar="N",
        help="Retry a polysemy Ollama call up to N total attempts before counting it as invalid (default: 3).",
    )
    parser.add_argument(
        "--polysemy-timeout-s",
        type=float,
        default=120.0,
        metavar="SECONDS",
        help="Timeout in seconds for each polysemy Ollama call attempt (default: 120.0).",
    )
    parser.add_argument(
        "--polysemy-retry-backoff",
        type=float,
        default=1.0,
        metavar="SECONDS",
        help="Base exponential backoff in seconds between polysemy retries (default: 1.0).",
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
    parser.add_argument(
        "--save-every",
        type=int,
        default=25,
        metavar="N",
        help="Flush and fsync the CSV output every N completed claims (default: 25).",
    )
    parser.add_argument(
        "--jobs",
        type=int,
        default=1,
        metavar="N",
        help="Number of claims to score concurrently (default: 1).",
    )
    parser.add_argument(
        "--sample",
        type=int,
        default=None,
        metavar="N",
        help="Select N claims from the input before processing.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for --sample (default: 42).",
    )
    parser.add_argument(
        "--sample-strategy",
        type=str,
        choices=("nested", "random"),
        default="nested",
        help=(
            "Subset selection strategy for --sample. "
            "`nested` shuffles once by seed and takes the first N claims, so "
            "15k is a subset of 30k with the same seed. `random` preserves the "
            "old one-off random sample behavior."
        ),
    )
    parser.add_argument(
        "--reuse-from",
        type=Path,
        action="append",
        default=[],
        metavar="CSV",
        help="Existing CSV result file to copy overlapping claims from before scoring the remainder.",
    )
    parser.add_argument(
        "--repair-output",
        action="store_true",
        help="Patch an existing CSV by recomputing selected fields for selected claims.",
    )
    parser.add_argument(
        "--repair-invalid",
        action="store_true",
        help="In --repair-output mode, patch all claims listed in the invalid-case sidecar log.",
    )
    parser.add_argument(
        "--rerun-fields",
        nargs="+",
        choices=ALL_SCORE_FIELDS,
        default=None,
        metavar="FIELD",
        help="Fields to recompute in --repair-output mode (default: all fields).",
    )
    parser.add_argument(
        "--claim",
        action="append",
        default=[],
        metavar="TEXT",
        help="Exact claim text to patch in --repair-output mode. Can be passed multiple times.",
    )
    parser.add_argument(
        "--row-number",
        action="append",
        type=int,
        default=[],
        metavar="N",
        help="1-based data-row number in the output CSV to patch in --repair-output mode. Can be passed multiple times.",
    )
    parser.add_argument(
        "--claims-file",
        type=Path,
        default=None,
        metavar="PATH",
        help="File of claims to patch in --repair-output mode. Supports .txt, .csv, or .jsonl.",
    )
    parser.add_argument(
        "--row-numbers-file",
        type=Path,
        default=None,
        metavar="PATH",
        help="File of 1-based row numbers to patch in --repair-output mode. Supports .txt, .csv, or .jsonl.",
    )
    parser.add_argument(
        "--invalid-log",
        type=Path,
        default=None,
        metavar="PATH",
        help="Optional path to the invalid-case sidecar log (default: alongside --output).",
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
    if args.save_every < 1:
        raise SystemExit("--save-every must be >= 1")
    if args.jobs < 1:
        raise SystemExit("--jobs must be >= 1")
    if args.polysemy_max_attempts < 1:
        raise SystemExit("--polysemy-max-attempts must be >= 1")
    if args.polysemy_timeout_s <= 0:
        raise SystemExit("--polysemy-timeout-s must be > 0")
    if args.polysemy_retry_backoff < 0:
        raise SystemExit("--polysemy-retry-backoff must be >= 0")
    if args.sample is not None and args.sample < 1:
        raise SystemExit("--sample must be >= 1")
    if args.reuse_from and fmt != "csv":
        raise SystemExit("--reuse-from currently supports CSV output only.")
    if args.repair_output and fmt != "csv":
        raise SystemExit("--repair-output currently supports CSV output only.")
    if args.repair_output and args.reuse_from:
        raise SystemExit("--reuse-from cannot be combined with --repair-output.")
    if args.repair_invalid and not args.repair_output:
        raise SystemExit("--repair-invalid requires --repair-output.")

    reuse_from_paths = []
    for p in args.reuse_from:
        resolved = p if p.is_absolute() else _REPO_ROOT.joinpath(p)
        if not resolved.exists():
            raise SystemExit(f"Reuse file not found: {resolved}")
        reuse_from_paths.append(resolved)

    selected_claims = list(args.claim)
    if args.claims_file is not None:
        claims_path = args.claims_file if args.claims_file.is_absolute() else _REPO_ROOT.joinpath(args.claims_file)
        if not claims_path.exists():
            raise SystemExit(f"Claims file not found: {claims_path}")
        selected_claims.extend(_load_claims_from_file(claims_path))

    selected_row_numbers = list(args.row_number)
    if args.row_numbers_file is not None:
        row_numbers_path = (
            args.row_numbers_file if args.row_numbers_file.is_absolute() else _REPO_ROOT.joinpath(args.row_numbers_file)
        )
        if not row_numbers_path.exists():
            raise SystemExit(f"Row numbers file not found: {row_numbers_path}")
        selected_row_numbers.extend(_load_row_numbers_from_file(row_numbers_path))

    invalid_log_path = args.invalid_log if args.invalid_log is not None else _default_invalid_log_path(out)
    if invalid_log_path is not None and not invalid_log_path.is_absolute():
        invalid_log_path = _REPO_ROOT.joinpath(invalid_log_path)

    if args.repair_output:
        repair_csv_output(
            output_path=out,
            use_llm_spec=args.use_llm,
            temporal_model=args.temporal_model,
            geographic_model=args.geographic_model,
            polysemy_model=args.polysemy_model,
            polysemy_base_url=str(args.polysemy_base_url).rstrip("/"),
            polysemy_timeout_s=args.polysemy_timeout_s,
            polysemy_max_attempts=args.polysemy_max_attempts,
            polysemy_retry_backoff_s=args.polysemy_retry_backoff,
            lexicon_path=lexicon,
            full_lexical_terms=args.full_lexical,
            verbose=args.verbose,
            log_every=args.log_every,
            jobs=args.jobs,
            repair_invalid=args.repair_invalid,
            invalid_log_path=invalid_log_path,
            rerun_fields=args.rerun_fields,
            selected_claims=selected_claims,
            selected_row_numbers=selected_row_numbers,
        )
        return

    run(
        input_path=inp,
        output_path=out,
        output_format=fmt,
        use_llm_spec=args.use_llm,
        temporal_model=args.temporal_model,
        geographic_model=args.geographic_model,
        polysemy_model=args.polysemy_model,
        polysemy_base_url=str(args.polysemy_base_url).rstrip("/"),
        polysemy_timeout_s=args.polysemy_timeout_s,
        polysemy_max_attempts=args.polysemy_max_attempts,
        polysemy_retry_backoff_s=args.polysemy_retry_backoff,
        lexicon_path=lexicon,
        full_lexical_terms=args.full_lexical,
        verbose=args.verbose,
        log_every=args.log_every,
        save_every=args.save_every,
        jobs=args.jobs,
        sample=args.sample,
        seed=args.seed,
        sample_strategy=args.sample_strategy,
        reuse_from_paths=reuse_from_paths,
    )


if __name__ == "__main__":
    main()
