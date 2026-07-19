#!/usr/bin/env python3
"""Concatenate SciNLP ambiguity outputs across train/dev/test splits."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any


SPLITS = ("train", "dev", "test")

STAGES = {
    "claim": {
        "input_pattern": "claim_ambiguity_{split}.csv",
        "output_name": "scinlp_claim_ambiguity_all.csv",
    },
    "evidence": {
        "input_pattern": "scinlp_{split}_evidence_ambiguity.csv",
        "output_name": "scinlp_evidence_ambiguity_all.csv",
    },
    "grounding": {
        "input_pattern": "scinlp_{split}_grounding_ambiguity.csv",
        "output_name": "scinlp_grounding_ambiguity_all.csv",
    },
    "reasoning": {
        "input_pattern": "scinlp_{split}_reasoning_ambiguity.csv",
        "output_name": "scinlp_reasoning_ambiguity_all.csv",
    },
}


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            rows.append(json.loads(line))
    return rows


def read_csv(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        return list(reader.fieldnames or []), list(reader)


def build_claim_maps(raw_dir: Path) -> dict[str, dict[str, dict[str, str]]]:
    maps: dict[str, dict[str, dict[str, str]]] = {}
    for split in SPLITS:
        raw_path = raw_dir / f"scinlp_{split}_claims.jsonl"
        rows = load_jsonl(raw_path)
        split_map: dict[str, dict[str, str]] = {}
        # Keep the FIRST occurrence of each claim text so a sentence repeated within a paper
        # maps to a single, deterministic claim_id (its first instance).
        for row in rows:
            claim = str(row.get("claim") or "")
            if not claim or claim in split_map:
                continue
            split_map[claim] = {
                "claim_id": str(row.get("id") or ""),
                "dataset": str(row.get("dataset") or ""),
                "split": str(row.get("split") or split),
            }
        maps[split] = split_map
    return maps


def concat_stage(
    *,
    stage: str,
    exp_dir: Path,
    out_dir: Path,
    claim_maps: dict[str, dict[str, dict[str, str]]],
) -> tuple[Path, int, int]:
    config = STAGES[stage]
    merged_rows: list[dict[str, str]] = []
    merged_fieldnames: list[str] | None = None
    dropped_duplicates = 0

    for split in SPLITS:
        path = exp_dir / config["input_pattern"].format(split=split)
        if not path.exists():
            raise SystemExit(f"Missing {stage} input for split {split}: {path}")
        fieldnames, rows = read_csv(path)
        if merged_fieldnames is None:
            merged_fieldnames = ["claim_id", "dataset", "split"] + fieldnames

        # A sentence repeated within a paper produces duplicate claim rows; keep only the
        # first occurrence per claim text so the analysis set has one row per unique claim.
        seen_claims: set[str] = set()
        for row in rows:
            claim = str(row.get("claim") or "")
            meta = claim_maps[split].get(claim)
            if meta is None:
                raise SystemExit(
                    f"Could not map claim back to raw SciNLP {split} metadata for stage {stage}: {claim!r}"
                )
            if claim in seen_claims:
                dropped_duplicates += 1
                continue
            seen_claims.add(claim)
            merged_rows.append(
                {
                    "claim_id": meta["claim_id"],
                    "dataset": meta["dataset"],
                    "split": meta["split"],
                    **row,
                }
            )

    if merged_fieldnames is None:
        raise SystemExit(f"No rows found for stage {stage}")

    output_path = out_dir / config["output_name"]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=merged_fieldnames)
        writer.writeheader()
        writer.writerows(merged_rows)
    return output_path, len(merged_rows), dropped_duplicates


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--experiment-dir",
        type=Path,
        default=Path("data/experiments/scinlp"),
        help="Directory containing the split-level SciNLP ambiguity outputs.",
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=Path("data/scinlp"),
        help="Directory containing scinlp_<split>_claims.jsonl files.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/experiments/scinlp/combined"),
        help="Directory for concatenated outputs.",
    )
    parser.add_argument(
        "--stages",
        nargs="+",
        choices=sorted(STAGES),
        default=sorted(STAGES),
        help="Which ambiguity stages to concatenate.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    claim_maps = build_claim_maps(args.raw_dir)
    for stage in args.stages:
        output_path, count, dropped = concat_stage(
            stage=stage,
            exp_dir=args.experiment_dir,
            out_dir=args.output_dir,
            claim_maps=claim_maps,
        )
        suffix = f" (deduped {dropped} repeated claim row(s))" if dropped else ""
        print(f"{stage}: saved {count} rows to {output_path}{suffix}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
