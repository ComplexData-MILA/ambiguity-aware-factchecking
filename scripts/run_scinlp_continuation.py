#!/usr/bin/env python3
"""Continue the SciNLP pipeline after the currently running jobs finish.

This script is designed to be started while the train evidence ambiguity job
and the dev/test veracity runs are already in flight. It will:

1. Wait for train evidence ambiguity to finish, then run train grounding and
   reasoning ambiguity plus validation.
2. Wait for dev/test veracity completion, then export scores_evidence, run
   claim ambiguity plus evidence/grounding/reasoning ambiguity, and validate.
3. Concatenate the final ambiguity outputs across train/dev/test.
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import sqlite3
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = REPO_ROOT / "data" / "scinlp"
EXP_DIR = REPO_ROOT / "data" / "experiments" / "scinlp"


def log(message: str) -> None:
    stamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{stamp}] {message}", flush=True)


def jsonl_count(path: Path) -> int:
    count = 0
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                count += 1
    return count


def csv_data_count(path: Path) -> int:
    if not path.exists():
        return 0
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return sum(1 for _ in csv.DictReader(handle))


def sqlite_completed_count(path: Path) -> int:
    if not path.exists():
        return 0
    conn = sqlite3.connect(path)
    try:
        row = conn.execute("SELECT COUNT(*) FROM claims WHERE status = 'completed'").fetchone()
        return int(row[0]) if row else 0
    finally:
        conn.close()


def wait_for_csv_rows(path: Path, expected: int, label: str, poll_seconds: float) -> None:
    while True:
        current = csv_data_count(path)
        if current >= expected:
            log(f"{label} is ready: {current}/{expected} rows")
            return
        log(f"Waiting for {label}: {current}/{expected} rows so far")
        time.sleep(poll_seconds)


def wait_for_sqlite_completion(path: Path, expected: int, label: str, poll_seconds: float) -> None:
    while True:
        current = sqlite_completed_count(path)
        if current >= expected:
            log(f"{label} is complete: {current}/{expected} completed claims")
            return
        log(f"Waiting for {label}: {current}/{expected} completed claims")
        time.sleep(poll_seconds)


def run_command(command: list[str], label: str) -> None:
    log(f"Starting {label}")
    log("Command: " + " ".join(command))
    subprocess.run(command, cwd=REPO_ROOT, check=True)
    log(f"Finished {label}")


def maybe_run_if_incomplete(command: list[str], output_path: Path, expected_rows: int, label: str) -> None:
    current_rows = csv_data_count(output_path)
    if current_rows >= expected_rows:
        log(f"Skipping {label}: {output_path} already has {current_rows}/{expected_rows} rows")
        return
    run_command(command, label)


def raw_paths_for_split(split: str) -> dict[str, Path]:
    return {
        "raw_jsonl": RAW_DIR / f"scinlp_{split}_claims.jsonl",
        "claim_ambiguity": EXP_DIR / f"claim_ambiguity_{split}.csv",
        "scores_evidence": EXP_DIR / f"scinlp_{split}_scores_evidence.csv",
        "evidence_ambiguity": EXP_DIR / f"scinlp_{split}_evidence_ambiguity.csv",
        "grounding_ambiguity": EXP_DIR / f"scinlp_{split}_grounding_ambiguity.csv",
        "reasoning_ambiguity": EXP_DIR / f"scinlp_{split}_reasoning_ambiguity.csv",
        "validation_report": EXP_DIR / f"scinlp_{split}_validation.json",
        "veracity_dir": EXP_DIR / f"veracity_{split}",
        "veracity_sqlite": EXP_DIR / f"veracity_{split}" / "veracity_results.sqlite",
    }


def export_scores(split: str) -> None:
    paths = raw_paths_for_split(split)
    run_command(
        [
            sys.executable,
            "scripts/export_scores_evidence.py",
            "--results-dir",
            str(paths["veracity_dir"].relative_to(REPO_ROOT)),
        ],
        f"{split} scores_evidence export",
    )
    run_dir_scores = paths["veracity_dir"] / "scores_evidence.csv"
    shutil.copyfile(run_dir_scores, paths["scores_evidence"])
    log(f"Copied canonical {split} scores_evidence to {paths['scores_evidence']}")


def validate_split(split: str, expected_rows: int) -> None:
    paths = raw_paths_for_split(split)
    run_command(
        [
            sys.executable,
            "scripts/validate_factcheck_pipeline.py",
            "--raw-jsonl",
            str(paths["raw_jsonl"].relative_to(REPO_ROOT)),
            "--claim-ambiguity",
            str(paths["claim_ambiguity"].relative_to(REPO_ROOT)),
            "--veracity-sqlite",
            str(paths["veracity_sqlite"].relative_to(REPO_ROOT)),
            "--scores-evidence",
            str(paths["scores_evidence"].relative_to(REPO_ROOT)),
            "--evidence-ambiguity",
            str(paths["evidence_ambiguity"].relative_to(REPO_ROOT)),
            "--grounding-ambiguity",
            str(paths["grounding_ambiguity"].relative_to(REPO_ROOT)),
            "--reasoning-ambiguity",
            str(paths["reasoning_ambiguity"].relative_to(REPO_ROOT)),
            "--expected-count",
            str(expected_rows),
            "--report-out",
            str(paths["validation_report"].relative_to(REPO_ROOT)),
        ],
        f"{split} pipeline validation",
    )


def process_split_post_veracity(split: str, expected_rows: int) -> None:
    paths = raw_paths_for_split(split)

    export_scores(split)

    maybe_run_if_incomplete(
        [
            sys.executable,
            "scripts/claim_ambiguity.py",
            "--input",
            str(paths["raw_jsonl"].relative_to(REPO_ROOT)),
            "--output",
            str(paths["claim_ambiguity"].relative_to(REPO_ROOT)),
            "--jobs",
            "4",
            "--polysemy-max-attempts",
            "3",
            "--save-every",
            "25",
            "--log-every",
            "50",
        ],
        paths["claim_ambiguity"],
        expected_rows,
        f"{split} claim ambiguity",
    )

    maybe_run_if_incomplete(
        [
            sys.executable,
            "scripts/evidence_ambiguity.py",
            "--input",
            str(paths["scores_evidence"].relative_to(REPO_ROOT)),
            "--output",
            str(paths["evidence_ambiguity"].relative_to(REPO_ROOT)),
            "--log-every",
            "25",
        ],
        paths["evidence_ambiguity"],
        expected_rows,
        f"{split} evidence ambiguity",
    )

    maybe_run_if_incomplete(
        [
            sys.executable,
            "scripts/grounding_ambiguity.py",
            "--input",
            str(paths["scores_evidence"].relative_to(REPO_ROOT)),
            "--output",
            str(paths["grounding_ambiguity"].relative_to(REPO_ROOT)),
            "--log-every",
            "25",
            "--resume",
            "--save-every",
            "25",
        ],
        paths["grounding_ambiguity"],
        expected_rows,
        f"{split} grounding ambiguity",
    )

    maybe_run_if_incomplete(
        [
            sys.executable,
            "scripts/reasoning_ambiguity.py",
            "--input",
            str(paths["scores_evidence"].relative_to(REPO_ROOT)),
            "--output",
            str(paths["reasoning_ambiguity"].relative_to(REPO_ROOT)),
            "--log-every",
            "25",
            "--resume",
            "--save-every",
            "25",
        ],
        paths["reasoning_ambiguity"],
        expected_rows,
        f"{split} reasoning ambiguity",
    )

    validate_split(split, expected_rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--poll-seconds",
        type=float,
        default=60.0,
        help="Polling interval while waiting on existing runs (default: 60s).",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    expected = {split: jsonl_count(raw_paths_for_split(split)["raw_jsonl"]) for split in ("train", "dev", "test")}

    train_paths = raw_paths_for_split("train")
    wait_for_csv_rows(
        train_paths["evidence_ambiguity"],
        expected["train"],
        "train evidence ambiguity",
        args.poll_seconds,
    )

    maybe_run_if_incomplete(
        [
            sys.executable,
            "scripts/grounding_ambiguity.py",
            "--input",
            str(train_paths["scores_evidence"].relative_to(REPO_ROOT)),
            "--output",
            str(train_paths["grounding_ambiguity"].relative_to(REPO_ROOT)),
            "--log-every",
            "25",
            "--resume",
            "--save-every",
            "25",
        ],
        train_paths["grounding_ambiguity"],
        expected["train"],
        "train grounding ambiguity",
    )

    maybe_run_if_incomplete(
        [
            sys.executable,
            "scripts/reasoning_ambiguity.py",
            "--input",
            str(train_paths["scores_evidence"].relative_to(REPO_ROOT)),
            "--output",
            str(train_paths["reasoning_ambiguity"].relative_to(REPO_ROOT)),
            "--log-every",
            "25",
            "--resume",
            "--save-every",
            "25",
        ],
        train_paths["reasoning_ambiguity"],
        expected["train"],
        "train reasoning ambiguity",
    )

    validate_split("train", expected["train"])

    for split in ("dev", "test"):
        paths = raw_paths_for_split(split)
        wait_for_sqlite_completion(
            paths["veracity_sqlite"],
            expected[split],
            f"{split} veracity",
            args.poll_seconds,
        )
        process_split_post_veracity(split, expected[split])

    run_command(
        [
            sys.executable,
            "scripts/concat_scinlp_ambiguity.py",
        ],
        "SciNLP ambiguity concatenation",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
