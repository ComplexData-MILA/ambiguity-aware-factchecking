#!/usr/bin/env python3
"""Carve a stratified LiveFact slice (default 500 claims) from bebxy/livefact_2025_12.

The source dataset (HF: bebxy/livefact_2025_12) has 6 splits covering the same
underlying news events at three evidence-timing offsets (minus_3/0/plus_3 days)
in two framings (cls/inf); we use the `0_cls` split only (same-day evidence,
classification framing) to avoid mixing temporal-availability conditions.

Each event has ~6 claim variants (~2 real / 2 fake / 2 ambiguous). Sampling is
stratified by (event_id, label) via largest-remainder apportionment, so the
slice is balanced across labels while spreading across as many distinct events
as possible rather than drawing multiple claims from a few events.

Emits:
  - data/experiments/livefact/veracity_slice_<N>.jsonl
        one record per claim (schema matches fever_4000/veracity_slice_4000.jsonl),
        the input to scripts/run_veracity_daily.py. livefact's 3-way label
        (real/fake/ambiguous) is mapped to the FEVER-style tag used by
        scripts/analyze_ambiguity_with_evidence.py:
            real -> veracity=true,    label=SUPPORTS
            fake -> veracity=false,   label=REFUTES
            ambiguous -> veracity=unknown, label=NOT ENOUGH INFO
  - data/experiments/livefact/livefact_claims_slice_<N>_metadata.csv
        event_id/event_title/context/evidence/evidence_count plus the original
        livefact label, for the evidence/grounding ambiguity stages.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from urllib.request import urlretrieve

import pandas as pd

REPO = Path(__file__).resolve().parents[1]
EXP = REPO / "data/experiments/livefact"
RAW_PARQUET = EXP / "_0_cls_raw.parquet"
PARQUET_URL = (
    "https://huggingface.co/datasets/bebxy/livefact_2025_12/resolve/"
    "refs%2Fconvert%2Fparquet/default/0_cls/0000.parquet"
)
SEED = 42

LABEL_MAP = {
    "real": ("true", "SUPPORTS"),
    "fake": ("false", "REFUTES"),
    "ambiguous": ("unknown", "NOT ENOUGH INFO"),
}


def ensure_raw() -> pd.DataFrame:
    EXP.mkdir(parents=True, exist_ok=True)
    if not RAW_PARQUET.exists():
        print(f"Downloading 0_cls split -> {RAW_PARQUET.relative_to(REPO)}")
        urlretrieve(PARQUET_URL, RAW_PARQUET)
    return pd.read_parquet(RAW_PARQUET)


def stratified_sample(df: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    """Largest-remainder apportionment over (event_id, label) groups, summing to n."""
    groups = list(df.groupby(["event_id", "label"]))
    sizes = {key: len(g) for key, g in groups}
    total = sum(sizes.values())
    raw = {k: n * s / total for k, s in sizes.items()}
    floors = {k: int(v) for k, v in raw.items()}
    remainder = n - sum(floors.values())
    order = sorted(raw, key=lambda k: raw[k] - floors[k], reverse=True)
    for k in order[:remainder]:
        floors[k] += 1

    parts = []
    for key, g in groups:
        take = min(floors[key], len(g))
        if take:
            parts.append(g.sample(n=take, random_state=seed))
    out = pd.concat(parts)
    out = out.sort_values(["event_id", "label"]).reset_index(drop=True)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=500, help="Slice size (default 500).")
    args = parser.parse_args()
    n = args.n

    df = ensure_raw()
    print(f"Loaded {len(df)} rows from 0_cls ({df['event_id'].nunique()} events)")

    sample = stratified_sample(df, n, SEED)
    assert len(sample) == n, f"got {len(sample)} != {n}"

    ids = [f"livefact_0cls_{i:04d}" for i in range(1, len(sample) + 1)]
    sample.insert(0, "id", ids)

    # --- veracity input jsonl (schema matches fever_4000/veracity_slice_4000.jsonl) ---
    jsonl_path = EXP / f"veracity_slice_{n}.jsonl"
    with jsonl_path.open("w", encoding="utf-8") as fh:
        for _, r in sample.iterrows():
            raw_label = str(r["label"]).strip().lower()
            veracity, label = LABEL_MAP[raw_label]
            rec = {
                "claim": r["claim"],
                "veracity": veracity,
                "label": label,
                "dataset": "livefact",
                "language": None,
                "source_url": None,
                "fact_check_url": None,
                "split": "0_cls",
                "id": r["id"],
            }
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"Wrote {len(sample)} claims -> {jsonl_path.relative_to(REPO)}")

    # --- metadata for evidence/grounding ambiguity stages ---
    meta = sample[
        ["id", "claim_id", "event_id", "event_title", "context", "evidence", "evidence_count", "label"]
    ].rename(columns={"label": "livefact_label"})
    meta = meta.copy()
    meta["evidence"] = meta["evidence"].apply(lambda ev: json.dumps(list(ev), default=str))
    meta_path = EXP / f"livefact_claims_slice_{n}_metadata.csv"
    meta.to_csv(meta_path, index=False)
    print(f"Wrote metadata -> {meta_path.relative_to(REPO)}")

    print("\nSlice label counts:")
    print(sample["label"].value_counts().to_string())
    print(f"\ndistinct events in slice: {sample['event_id'].nunique()} / {len(sample)} claims")
    print(f"unique claims: {sample['claim'].nunique()} / {len(sample)}")


if __name__ == "__main__":
    main()
