#!/usr/bin/env python3
"""Orchestrate FaVIQ extrinsic ambiguity scoring (evidence -> reasoning -> grounding).

Runs one stage at a time (never mixed, per the M4 Max Ollama throughput notes:
reasoning's short calls starve grounding). Each stage is sharded across processes
by splitting the scores_evidence CSV row-wise (CSV-safe via pandas, since
analysis_text/evidence carry embedded newlines) and merged back by `claim`.

Outputs (consumed by analyze_ambiguity_with_evidence.py, dataset "faviq"):
  data/experiments/faviq/faviq_claims_slice_1000_{evidence,reasoning,grounding}_ambiguity.csv
"""
from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[1]
PY = sys.executable
EXP = REPO / "data/experiments/faviq"
SCORES = EXP / "faviq_claims_slice_1000_scores_evidence.csv"
SHARD_DIR = EXP / "_ambiguity_shards"
LOG_DIR = EXP / "_ambiguity_logs"

# stage -> (script, n_shards, resume_supported)
STAGES = {
    "evidence": ("evidence_ambiguity.py", 2, False),
    "reasoning": ("reasoning_ambiguity.py", 2, True),
    "grounding": ("grounding_ambiguity.py", 3, True),
}


def _shard_frames(df: pd.DataFrame, n: int) -> list[pd.DataFrame]:
    # round-robin split keeps each shard's per-row cost mix similar
    return [df.iloc[i::n].reset_index(drop=True) for i in range(n)]


def run_stage(stage: str) -> Path:
    script, n_shards, resume = STAGES[stage]
    SHARD_DIR.mkdir(parents=True, exist_ok=True)
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    final_out = EXP / f"faviq_claims_slice_1000_{stage}_ambiguity.csv"

    df = pd.read_csv(SCORES)
    shards = _shard_frames(df, n_shards)
    procs = []
    out_paths = []
    for idx, shard in enumerate(shards):
        in_path = SHARD_DIR / f"{stage}_in_{idx}.csv"
        out_path = SHARD_DIR / f"{stage}_out_{idx}.csv"
        shard.to_csv(in_path, index=False)
        out_paths.append(out_path)
        cmd = [PY, str(REPO / "scripts" / script),
               "--input", str(in_path), "--output", str(out_path)]
        if resume:
            cmd += ["--resume", "--save-every", "10"]
        log = (LOG_DIR / f"{stage}_{idx}.log").open("w")
        print(f"[{stage}] launching shard {idx} ({len(shard)} rows) -> {out_path.name}")
        procs.append(subprocess.Popen(cmd, cwd=str(REPO), stdout=log, stderr=subprocess.STDOUT,
                                      env={**_env()}))

    # wait for all shards
    failed = False
    for idx, p in enumerate(procs):
        rc = p.wait()
        print(f"[{stage}] shard {idx} exited rc={rc}")
        if rc != 0:
            failed = True
    if failed:
        raise SystemExit(f"[{stage}] a shard failed; see {LOG_DIR}")

    # merge by claim (first occurrence wins; drop empty)
    merged = pd.concat([pd.read_csv(p) for p in out_paths], ignore_index=True)
    merged = merged.drop_duplicates(subset="claim", keep="first").reset_index(drop=True)
    merged.to_csv(final_out, index=False)
    print(f"[{stage}] merged {len(merged)} rows -> {final_out.relative_to(REPO)}")
    return final_out


def _env() -> dict:
    import os
    e = dict(os.environ)
    e["PYTHONPATH"] = str(REPO)
    return e


def main() -> None:
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stages", nargs="+", default=["evidence", "reasoning", "grounding"],
                        choices=list(STAGES))
    args = parser.parse_args()

    for stage in args.stages:
        t0 = time.time()
        print(f"\n===== STAGE: {stage} =====")
        run_stage(stage)
        print(f"[{stage}] done in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
