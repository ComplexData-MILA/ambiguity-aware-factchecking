#!/usr/bin/env python3
"""Carve a stratified FaVIQ slice (default 1000 claims) from the 15k intrinsic set.

Mirrors the FEVER-4000 setup: samples proportionally by (split x label) with a
fixed seed, assigns stable FEVER-style ids (faviq_amb15k_NNNN), and emits:

  - data/experiments/faviq/veracity_slice_<N>.jsonl
        one record per claim (schema matches fever_4000/veracity_slice_4000.jsonl),
        the input to scripts/run_veracity_daily.py.
  - data/experiments/faviq/faviq_claims_slice_<N>_claim_ambiguity.csv
        the intrinsic (claim) ambiguity rows for exactly those claims,
        reusing the already-computed 15k scores (the analysis merge key is `claim`;
        an `id` column is prepended to match the veracity dataset_id).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[1]
EXP = REPO / "data/experiments/faviq"
SRC = EXP / "claim_ambiguity_15k.csv"
SEED = 42

CLAIM_DIMS = ["polysemy", "vagueness", "temporal_underspecification", "geo_underspecification"]


def stratified_sample(df: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    """Proportional (split x label) allocation summing to exactly n, largest-remainder rounded."""
    groups = list(df.groupby(["split", "label"]))
    sizes = {key: len(g) for key, g in groups}
    total = sum(sizes.values())
    # Exact proportional quotas via largest-remainder (Hamilton) apportionment.
    raw = {k: n * s / total for k, s in sizes.items()}
    floors = {k: int(v) for k, v in raw.items()}
    remainder = n - sum(floors.values())
    order = sorted(raw, key=lambda k: raw[k] - floors[k], reverse=True)
    for k in order[:remainder]:
        floors[k] += 1

    parts = []
    for key, g in groups:
        take = min(floors[key], len(g))
        parts.append(g.sample(n=take, random_state=seed))
    out = pd.concat(parts)
    # Deterministic order: by split, then label, then original row order.
    out = out.sort_values(["split", "label"]).reset_index(drop=True)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=1000, help="Slice size (default 1000).")
    args = parser.parse_args()
    n = args.n

    df = pd.read_csv(SRC, dtype={"veracity": str})
    print(f"Loaded {len(df)} rows from {SRC.relative_to(REPO)}")

    sample = stratified_sample(df, n, SEED)
    assert len(sample) == n, f"got {len(sample)} != {n}"

    ids = [f"faviq_amb15k_{i:04d}" for i in range(1, len(sample) + 1)]
    sample.insert(0, "id", ids)

    # --- veracity input jsonl (schema matches fever_4000/veracity_slice_4000.jsonl) ---
    jsonl_path = EXP / f"veracity_slice_{n}.jsonl"
    with jsonl_path.open("w", encoding="utf-8") as fh:
        for _, r in sample.iterrows():
            ver = str(r["veracity"]).strip().lower()
            ver = "true" if ver in {"true", "supports", "supported", "1"} else "false"
            rec = {
                "claim": r["claim"],
                "veracity": ver,
                "label": str(r["label"]).strip().upper(),
                "dataset": "faviq",
                "language": None,
                "source_url": None,
                "fact_check_url": None,
                "split": r["split"],
                "id": r["id"],
            }
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"Wrote {len(sample)} claims -> {jsonl_path.relative_to(REPO)}")

    # --- intrinsic (claim) ambiguity subset: reuse the 15k scores for these claims ---
    intrinsic_cols = ["id", "claim", "veracity", *CLAIM_DIMS, "label", "dataset", "split"]
    intrinsic = sample[intrinsic_cols].copy()
    intr_path = EXP / f"faviq_claims_slice_{n}_claim_ambiguity.csv"
    intrinsic.to_csv(intr_path, index=False)
    print(f"Wrote intrinsic subset -> {intr_path.relative_to(REPO)}")

    # sanity summary
    print("\nSlice split x label:")
    print(sample.groupby(["split", "label"]).size().to_string())
    print(f"\nunique claims: {sample['claim'].nunique()} / {len(sample)}")


if __name__ == "__main__":
    main()
