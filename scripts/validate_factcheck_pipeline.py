#!/usr/bin/env python3
"""Validate a claim-ambiguity/veracity/downstream ambiguity pipeline slice."""

from __future__ import annotations

import argparse
import csv
import json
import sqlite3
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

try:
    csv.field_size_limit(sys.maxsize)
except OverflowError:
    csv.field_size_limit(2**31 - 1)


CLAIM_AMBIGUITY_COLUMNS = [
    "claim",
    "veracity",
    "polysemy",
    "vagueness",
    "temporal_underspecification",
    "geo_underspecification",
    "label",
    "dataset",
    "split",
]

SCORES_EVIDENCE_COLUMNS = [
    "claim",
    "claim_text",
    "dataset_id",
    "remote_claim_id",
    "completed_at",
    "veracity_score",
    "analysis_text",
    "evidence",
    "n_sources",
]

EVIDENCE_AMBIGUITY_COLUMNS = [
    "claim",
    "evidence",
    "evidence_contradiction",
    "evidence_gaps",
    "evidence_timlines",
]

GROUNDING_AMBIGUITY_COLUMNS = [
    "claim",
    "evidence",
    "analysis",
    "false_attribution",
    "instruction_ambiguity",
    "n_citations",
    "phantom_count",
    "false_attribution_error",
    "instruction_ambiguity_error",
]

REASONING_AMBIGUITY_COLUMNS = [
    "claim",
    "veracity_score",
    "analysis",
    "evidence",
    "ambiguity_awareness_failure",
    "evidence_reasoning_failure",
    "internal_contradiction",
    "temporal_reasoning_failure",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-jsonl", required=True, type=Path)
    parser.add_argument("--claim-ambiguity", required=True, type=Path)
    parser.add_argument("--veracity-sqlite", required=True, type=Path)
    parser.add_argument("--scores-evidence", required=True, type=Path)
    parser.add_argument("--evidence-ambiguity", type=Path)
    parser.add_argument("--grounding-ambiguity", type=Path)
    parser.add_argument("--reasoning-ambiguity", type=Path)
    parser.add_argument("--expected-count", type=int)
    parser.add_argument("--report-out", type=Path)
    parser.add_argument(
        "--require-complete",
        action="store_true",
        help="Exit non-zero unless every expected stage is complete.",
    )
    return parser.parse_args()


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open() as handle:
        for lineno, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{lineno}: invalid JSON: {exc}") from exc
            rows.append(row)
    return rows


def load_csv_rows(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open(newline="") as handle:
        reader = csv.DictReader(handle)
        fieldnames = reader.fieldnames or []
        rows = list(reader)
    return fieldnames, rows


def coerce_float(value: Any) -> float:
    return float(str(value).strip())


def coerce_int(value: Any) -> int:
    return int(str(value).strip())


def parse_json_object(value: str) -> dict[str, Any]:
    obj = json.loads(value)
    if not isinstance(obj, dict):
        raise ValueError(f"expected JSON object, got {type(obj).__name__}")
    return obj


def base_stage(path: Path | None, expected_count: int | None) -> dict[str, Any]:
    return {
        "path": str(path) if path is not None else None,
        "exists": bool(path and path.exists()),
        "expected_count": expected_count,
        "row_count": None,
        "status": "missing" if path and not path.exists() else "unknown",
        "issues": [],
        "details": {},
    }


def finalize_stage(stage: dict[str, Any], *, allow_partial: bool = False) -> dict[str, Any]:
    issues = stage["issues"]
    expected = stage["expected_count"]
    rows = stage["row_count"]

    if stage["status"] == "missing":
        return stage
    if issues:
        stage["status"] = "invalid"
        return stage
    if expected is None or rows is None:
        stage["status"] = "complete"
        return stage
    if rows == expected:
        stage["status"] = "complete"
        return stage
    if allow_partial and 0 <= rows < expected:
        stage["status"] = "partial"
        return stage
    stage["status"] = "invalid"
    stage["issues"].append(f"row count {rows} does not match expected {expected}")
    return stage


def validate_raw_claims(raw_rows: list[dict[str, Any]], expected_count: int | None) -> dict[str, Any]:
    stage = {
        "path": None,
        "exists": True,
        "expected_count": expected_count,
        "row_count": len(raw_rows),
        "status": "unknown",
        "issues": [],
        "details": {},
    }
    required = {"claim", "veracity", "label", "dataset", "split", "id"}
    for column in sorted(required):
        if any(column not in row for row in raw_rows):
            stage["issues"].append(f"missing required key '{column}' in raw JSONL rows")
            break

    if expected_count is not None and len(raw_rows) != expected_count:
        stage["issues"].append(
            f"raw JSONL row count {len(raw_rows)} does not match expected {expected_count}"
        )

    claims = [row.get("claim", "") for row in raw_rows]
    ids = [row.get("id", "") for row in raw_rows]
    duplicate_claims = len(claims) - len(set(claims))
    duplicate_ids = len(ids) - len(set(ids))
    # Duplicate claim *texts* are legitimate for corpus-derived datasets (e.g. the same
    # sentence occurring in more than one SciNLP paper). Rows are keyed on unique ``id`` and
    # veracity is computed per id, so a repeated claim string is harmless: it is recorded as
    # a warning in details rather than a hard failure. Duplicate ids remain a hard failure.
    if duplicate_ids:
        stage["issues"].append(f"found {duplicate_ids} duplicate raw ids")

    stage["details"] = {
        "duplicate_claims": duplicate_claims,
        "duplicate_ids": duplicate_ids,
        "first_id": ids[0] if ids else None,
        "last_id": ids[-1] if ids else None,
    }
    if duplicate_claims:
        stage["details"]["duplicate_claims_warning"] = (
            f"{duplicate_claims} duplicate raw claim text entries (allowed; ids are unique)"
        )
    return finalize_stage(stage)


def validate_claim_ambiguity(path: Path, raw_rows: list[dict[str, Any]]) -> dict[str, Any]:
    stage = base_stage(path, len(raw_rows))
    if not path.exists():
        return stage

    fieldnames, rows = load_csv_rows(path)
    stage["row_count"] = len(rows)
    if fieldnames != CLAIM_AMBIGUITY_COLUMNS:
        stage["issues"].append(
            f"unexpected columns: {fieldnames}; expected {CLAIM_AMBIGUITY_COLUMNS}"
        )

    # claim_ambiguity.py scores rows in parallel (``--jobs``) and may emit them out of raw
    # order, so validate its identifying content as an order-independent multiset rather than
    # by positional index. This still catches missing/extra/wrong claims and metadata, but
    # tolerates a pure reordering (which is semantically irrelevant for intrinsic ambiguity).
    meta_columns = ["claim", "veracity", "label", "dataset", "split"]
    raw_multiset = Counter(
        tuple(str(raw.get(column, "")) for column in meta_columns) for raw in raw_rows
    )
    csv_multiset = Counter(
        tuple(row.get(column, "") for column in meta_columns) for row in rows
    )
    if csv_multiset != raw_multiset:
        missing = raw_multiset - csv_multiset
        extra = csv_multiset - raw_multiset
        detail = ""
        if missing:
            detail = f"; e.g. missing claim {next(iter(missing))[0]!r}"
        elif extra:
            detail = f"; e.g. unexpected claim {next(iter(extra))[0]!r}"
        stage["issues"].append(
            f"claim_ambiguity content does not match raw claims as a multiset "
            f"({sum(missing.values())} missing, {sum(extra.values())} extra){detail}"
        )

    numeric_columns = [
        "polysemy",
        "vagueness",
        "temporal_underspecification",
        "geo_underspecification",
    ]
    for idx, row in enumerate(rows, start=1):
        for column in numeric_columns:
            try:
                value = coerce_float(row[column])
            except (KeyError, ValueError) as exc:
                stage["issues"].append(f"row {idx} invalid float in '{column}': {exc}")
                break
            if not 0.0 <= value <= 1.0:
                stage["issues"].append(f"row {idx} '{column}'={value} is outside [0, 1]")
                break
        if stage["issues"]:
            break

    return finalize_stage(stage)


def validate_veracity_sqlite(path: Path, raw_rows: list[dict[str, Any]]) -> dict[str, Any]:
    stage = base_stage(path, len(raw_rows))
    if not path.exists():
        return stage

    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    try:
        counts = {
            "claims_total": conn.execute("select count(*) from claims").fetchone()[0],
            "claims_completed": conn.execute(
                "select count(*) from claims where status = 'completed'"
            ).fetchone()[0],
            "claims_failed": conn.execute(
                "select count(*) from claims where status = 'failed'"
            ).fetchone()[0],
            "claims_pending": conn.execute(
                "select count(*) from claims where status not in ('completed', 'failed') or status is null"
            ).fetchone()[0],
            "analyses_total": conn.execute("select count(*) from analyses").fetchone()[0],
            "searches_total": conn.execute("select count(*) from searches").fetchone()[0],
            "sources_total": conn.execute("select count(*) from sources").fetchone()[0],
            "latest_completed": conn.execute("select max(completed_at) from claims").fetchone()[0],
        }
        rows = conn.execute(
            "select dataset_id, claim_text, status from claims order by id"
        ).fetchall()
    finally:
        conn.close()

    stage["row_count"] = counts["claims_total"]
    stage["details"] = counts

    if counts["claims_completed"] != len(raw_rows):
        stage["issues"].append(
            f"completed claims {counts['claims_completed']} does not match expected {len(raw_rows)}"
        )
    if counts["claims_failed"] != 0:
        stage["issues"].append(f"veracity sqlite contains {counts['claims_failed']} failed claims")
    if counts["claims_pending"] != 0:
        stage["issues"].append(
            f"veracity sqlite contains {counts['claims_pending']} non-terminal claims"
        )

    for idx, row in enumerate(rows, start=1):
        if idx > len(raw_rows):
            stage["issues"].append(f"sqlite row {idx} exceeds raw slice length")
            break
        raw = raw_rows[idx - 1]
        if row["dataset_id"] != raw["id"]:
            stage["issues"].append(
                f"sqlite row {idx} dataset_id mismatch: {row['dataset_id']!r} != {raw['id']!r}"
            )
            break
        if row["claim_text"] != raw["claim"]:
            stage["issues"].append(
                f"sqlite row {idx} claim mismatch: {row['claim_text']!r} != {raw['claim']!r}"
            )
            break
        if row["status"] != "completed":
            stage["issues"].append(
                f"sqlite row {idx} status is {row['status']!r}, expected 'completed'"
            )
            break

    return finalize_stage(stage)


def validate_scores_evidence(
    path: Path,
    raw_rows: list[dict[str, Any]],
    veracity_sqlite: Path,
) -> dict[str, Any]:
    stage = base_stage(path, len(raw_rows))
    if not path.exists():
        return stage

    fieldnames, rows = load_csv_rows(path)
    stage["row_count"] = len(rows)
    if fieldnames != SCORES_EVIDENCE_COLUMNS:
        stage["issues"].append(
            f"unexpected columns: {fieldnames}; expected {SCORES_EVIDENCE_COLUMNS}"
        )

    sibling_export = veracity_sqlite.parent / "scores_evidence.csv"
    if sibling_export.exists():
        _, sibling_rows = load_csv_rows(sibling_export)
        if len(sibling_rows) != len(rows):
            stage["issues"].append(
                f"canonical scores_evidence has {len(rows)} rows but run-dir export has {len(sibling_rows)}"
            )
        else:
            for idx, (left, right) in enumerate(zip(rows, sibling_rows), start=1):
                for column in ["claim", "claim_text", "dataset_id", "veracity_score", "n_sources"]:
                    if left.get(column, "") != right.get(column, ""):
                        stage["issues"].append(
                            f"canonical/run-dir scores_evidence mismatch at row {idx} column '{column}'"
                        )
                        break
                if stage["issues"]:
                    break

    for idx, row in enumerate(rows, start=1):
        if idx > len(raw_rows):
            stage["issues"].append(f"scores_evidence row {idx} exceeds raw slice length")
            break
        raw = raw_rows[idx - 1]
        if row.get("claim") != raw["claim"]:
            stage["issues"].append(
                f"scores_evidence row {idx} claim mismatch: {row.get('claim')!r} != {raw['claim']!r}"
            )
            break
        if row.get("claim_text") != raw["claim"]:
            stage["issues"].append(
                f"scores_evidence row {idx} claim_text mismatch: {row.get('claim_text')!r} != {raw['claim']!r}"
            )
            break
        if row.get("dataset_id") != raw["id"]:
            stage["issues"].append(
                f"scores_evidence row {idx} dataset_id mismatch: {row.get('dataset_id')!r} != {raw['id']!r}"
            )
            break
        if not row.get("analysis_text", "").strip():
            stage["issues"].append(f"scores_evidence row {idx} has empty analysis_text")
            break
        if not row.get("remote_claim_id", "").strip():
            stage["issues"].append(f"scores_evidence row {idx} has empty remote_claim_id")
            break
        try:
            veracity_score = coerce_float(row["veracity_score"])
            n_sources = coerce_int(row["n_sources"])
            evidence = parse_json_object(row["evidence"])
        except (KeyError, ValueError, json.JSONDecodeError) as exc:
            stage["issues"].append(f"scores_evidence row {idx} is invalid: {exc}")
            break
        if not 0.0 <= veracity_score <= 1.0:
            stage["issues"].append(
                f"scores_evidence row {idx} veracity_score={veracity_score} is outside [0, 1]"
            )
            break
        if n_sources < 0:
            stage["issues"].append(f"scores_evidence row {idx} n_sources={n_sources} is negative")
            break
        if n_sources != len(evidence):
            stage["issues"].append(
                f"scores_evidence row {idx} n_sources={n_sources} but parsed {len(evidence)} evidence items"
            )
            break

    return finalize_stage(stage)


def validate_claim_only_output(
    path: Path | None,
    raw_rows: list[dict[str, Any]],
    expected_columns: list[str],
    label: str,
) -> dict[str, Any]:
    if path is None:
        stage = base_stage(path, len(raw_rows))
        stage["status"] = "missing"
        return stage

    stage = base_stage(path, len(raw_rows))
    if not path.exists():
        return stage

    fieldnames, rows = load_csv_rows(path)
    stage["row_count"] = len(rows)
    if fieldnames != expected_columns:
        stage["issues"].append(
            f"unexpected columns: {fieldnames}; expected {expected_columns}"
        )

    undefined_contradiction = 0
    unknown_grounding = 0
    grounding_error_rows = 0

    for idx, row in enumerate(rows, start=1):
        if idx > len(raw_rows):
            stage["issues"].append(f"{label} row {idx} exceeds raw slice length")
            break
        raw = raw_rows[idx - 1]
        if row.get("claim") != raw["claim"]:
            stage["issues"].append(
                f"{label} row {idx} claim mismatch: {row.get('claim')!r} != {raw['claim']!r}"
            )
            break
        evidence_value = row.get("evidence")
        if evidence_value is not None:
            try:
                parse_json_object(evidence_value)
            except (ValueError, json.JSONDecodeError) as exc:
                stage["issues"].append(f"{label} row {idx} has invalid evidence JSON: {exc}")
                break

        if label == "evidence_ambiguity":
            value = row.get("evidence_contradiction", "").strip()
            if not value:
                undefined_contradiction += 1
            else:
                try:
                    contradiction = coerce_float(value)
                except ValueError as exc:
                    stage["issues"].append(f"{label} row {idx} invalid evidence_contradiction: {exc}")
                    break
                if not 0.0 <= contradiction <= 1.0:
                    stage["issues"].append(
                        f"{label} row {idx} evidence_contradiction={contradiction} is outside [0, 1]"
                    )
                    break

        if label == "grounding_ambiguity":
            if not row.get("analysis", "").strip():
                stage["issues"].append(f"{label} row {idx} has empty analysis")
                break
            false_attr = row.get("false_attribution", "").strip()
            instr = row.get("instruction_ambiguity", "").strip()
            has_error_text = bool(
                row.get("false_attribution_error", "").strip()
                or row.get("instruction_ambiguity_error", "").strip()
            )
            if has_error_text:
                grounding_error_rows += 1
            if false_attr == "unknown" or instr == "unknown":
                unknown_grounding += 1
            else:
                for column in ["false_attribution", "instruction_ambiguity"]:
                    try:
                        coerce_float(row[column])
                    except (KeyError, ValueError) as exc:
                        stage["issues"].append(f"{label} row {idx} invalid '{column}': {exc}")
                        break
            if stage["issues"]:
                break
            for column in ["n_citations", "phantom_count"]:
                value = row.get(column, "").strip()
                if not value:
                    continue
                try:
                    coerce_int(value)
                except ValueError as exc:
                    stage["issues"].append(f"{label} row {idx} invalid '{column}': {exc}")
                    break
            if stage["issues"]:
                break

        if label == "reasoning_ambiguity":
            if not row.get("analysis", "").strip():
                stage["issues"].append(f"{label} row {idx} has empty analysis")
                break
            try:
                score = coerce_float(row["veracity_score"])
            except (KeyError, ValueError) as exc:
                stage["issues"].append(f"{label} row {idx} invalid veracity_score: {exc}")
                break
            if not 0.0 <= score <= 1.0:
                stage["issues"].append(
                    f"{label} row {idx} veracity_score={score} is outside [0, 1]"
                )
                break
            for column in [
                "ambiguity_awareness_failure",
                "evidence_reasoning_failure",
                "internal_contradiction",
                "temporal_reasoning_failure",
            ]:
                value = row.get(column, "")
                if value not in {"0", "1", "0.0", "1.0"}:
                    stage["issues"].append(
                        f"{label} row {idx} expected binary value in '{column}', got {value!r}"
                    )
                    break
            if stage["issues"]:
                break

    if label == "evidence_ambiguity":
        stage["details"]["undefined_evidence_contradiction"] = undefined_contradiction
    if label == "grounding_ambiguity":
        stage["details"]["unknown_grounding_rows"] = unknown_grounding
        stage["details"]["grounding_error_rows"] = grounding_error_rows
        if stage["row_count"] == stage["expected_count"] and (unknown_grounding or grounding_error_rows):
            stage["issues"].append(
                "grounding output reached expected row count but still contains unknown/error rows"
            )

    return finalize_stage(stage, allow_partial=True)


def stage_summary(name: str, stage: dict[str, Any]) -> str:
    count = stage["row_count"]
    expected = stage["expected_count"]
    base = f"[{stage['status'].upper()}] {name}"
    if count is not None and expected is not None:
        base += f": {count}/{expected} rows"
    elif count is not None:
        base += f": {count} rows"
    if stage["issues"]:
        base += f" | {stage['issues'][0]}"
    return base


def main() -> int:
    args = parse_args()
    raw_rows = load_jsonl(args.raw_jsonl)
    expected_count = args.expected_count or len(raw_rows)

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "expected_count": expected_count,
        "stages": {},
    }

    stages = report["stages"]
    stages["raw_claims"] = validate_raw_claims(raw_rows, expected_count)
    stages["claim_ambiguity"] = validate_claim_ambiguity(args.claim_ambiguity, raw_rows)
    stages["veracity_sqlite"] = validate_veracity_sqlite(args.veracity_sqlite, raw_rows)
    stages["scores_evidence"] = validate_scores_evidence(
        args.scores_evidence,
        raw_rows,
        args.veracity_sqlite,
    )
    stages["evidence_ambiguity"] = validate_claim_only_output(
        args.evidence_ambiguity,
        raw_rows,
        EVIDENCE_AMBIGUITY_COLUMNS,
        "evidence_ambiguity",
    )
    stages["grounding_ambiguity"] = validate_claim_only_output(
        args.grounding_ambiguity,
        raw_rows,
        GROUNDING_AMBIGUITY_COLUMNS,
        "grounding_ambiguity",
    )
    stages["reasoning_ambiguity"] = validate_claim_only_output(
        args.reasoning_ambiguity,
        raw_rows,
        REASONING_AMBIGUITY_COLUMNS,
        "reasoning_ambiguity",
    )

    hard_failures = []
    required_complete = [
        "raw_claims",
        "claim_ambiguity",
        "veracity_sqlite",
        "scores_evidence",
    ]
    for name, stage in stages.items():
        if stage["status"] == "invalid":
            hard_failures.append(name)
        if name in required_complete and stage["status"] != "complete":
            hard_failures.append(name)

    all_complete = all(stage["status"] == "complete" for stage in stages.values())
    integrity_ok = not hard_failures
    pending = [name for name, stage in stages.items() if stage["status"] in {"partial", "missing"}]
    report["integrity_ok"] = integrity_ok
    report["all_complete"] = all_complete
    report["pending_stages"] = pending
    report["hard_failures"] = sorted(set(hard_failures))

    for name, stage in stages.items():
        print(stage_summary(name, stage))
    print(f"Integrity OK: {'yes' if integrity_ok else 'no'}")
    print(f"All stages complete: {'yes' if all_complete else 'no'}")
    if pending:
        print(f"Pending stages: {', '.join(pending)}")

    if args.report_out:
        args.report_out.parent.mkdir(parents=True, exist_ok=True)
        args.report_out.write_text(json.dumps(report, indent=2) + "\n")
        print(f"Report written to {args.report_out}")

    if not integrity_ok:
        return 1
    if args.require_complete and not all_complete:
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
