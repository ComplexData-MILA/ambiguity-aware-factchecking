#!/usr/bin/env python3
"""Prepare a COVIDFact judge sample with full pipeline-required fields.

Creates a stratified sample CSV with:
  - claim_id
  - claim
  - context
  - veracity_label
  - ground_truth_ambiguous
  - veracity_score
  - analysis_text
  - evidence_json
  - n_evidence_used
  - dataset
  - split

This script is independent from existing LiveFact judge sample generation and
does not overwrite those files unless asked explicitly.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from urllib.parse import urlparse

import pandas as pd

REPO = Path(__file__).resolve().parents[1]

DEFAULT_CLAIM_CSV = REPO / "data" / "experiments" / "covidfact" / "covidfact_claims_full_claim_ambiguity.csv"
DEFAULT_EVIDENCE_CSV = REPO / "data" / "experiments" / "covidfact" / "covidfact_claims_full_evidence_ambiguity.csv"
DEFAULT_VERACITY_CSV = REPO / "data" / "experiments" / "covidfact" / "covidfact_veracity_results_full.csv"
DEFAULT_OUT_CSV = REPO / "data" / "experiments" / "judge_agreement_covidfact" / "sample_100.csv"


def norm_claim(text: object) -> str:
    return " ".join(str(text or "").strip().lower().split())


def normalize_label(text: object) -> str:
    val = str(text or "").strip().upper().replace("_", " ").replace("-", " ")
    if val in {"SUPPORTED", "SUPPORT", "SUPPORTS", "TRUE", "REAL"}:
        return "SUPPORTS"
    if val in {"REFUTED", "REFUTE", "REFUTES", "FALSE", "FAKE"}:
        return "REFUTES"
    if val in {"NOT ENOUGH INFO", "NEI", "UNKNOWN", "AMBIGUOUS"}:
        return "NOT ENOUGH INFO"
    return val if val else "MISSING"


def parse_evidence_map(raw: object) -> dict[str, str]:
    s = str(raw or "").strip()
    if not s:
        return {}
    try:
        obj = json.loads(s)
    except Exception:
        return {}
    if not isinstance(obj, dict):
        return {}
    out: dict[str, str] = {}
    for k, v in obj.items():
        key = str(k or "").strip()
        val = str(v or "").strip()
        if key:
            out[key] = val
    return out


def source_name_from_url(url: str) -> str:
    host = (urlparse(url).hostname or "").lower()
    if host.startswith("www."):
        host = host[4:]
    return host


def evidence_map_to_items(evidence_map: dict[str, str], cap: int) -> list[dict[str, str]]:
    items: list[dict[str, str]] = []
    for idx, (url, text) in enumerate(evidence_map.items()):
        if idx >= cap:
            break
        source = source_name_from_url(url)
        snippet = text if text else url
        payload = f"{snippet} ({source})" if source else snippet
        items.append({"id": f"e{idx}", "text": payload})
    return items


def allocate_stratified_counts(value_counts: pd.Series, n_total: int) -> dict[str, int]:
    total = int(value_counts.sum())
    if total == 0:
        return {}
    raw = {k: (n_total * (v / total)) for k, v in value_counts.items()}
    base = {k: int(raw[k]) for k in raw}
    remainder = n_total - sum(base.values())
    if remainder > 0:
        order = sorted(raw, key=lambda k: raw[k] - base[k], reverse=True)
        for k in order[:remainder]:
            base[k] += 1
    return base


def build_sample(
    *,
    claim_csv: Path,
    evidence_csv: Path,
    veracity_csv: Path,
    out_csv: Path,
    n_total: int,
    seed: int,
    evidence_cap: int,
) -> pd.DataFrame:
    claim_df = pd.read_csv(claim_csv)
    evidence_df = pd.read_csv(evidence_csv)
    veracity_df = pd.read_csv(veracity_csv)

    claim_df = claim_df.rename(columns={"label": "claim_label"})
    claim_df["claim_norm"] = claim_df["claim"].apply(norm_claim)
    evidence_df["claim_norm"] = evidence_df["claim"].apply(norm_claim)
    veracity_df["claim_norm"] = veracity_df["claim_text"].apply(norm_claim)

    merged = claim_df.merge(
        veracity_df[["claim_norm", "claim_id", "veracity_score", "analysis_text", "evidence"]],
        on="claim_norm",
        how="inner",
    )
    merged = merged.merge(
        evidence_df[["claim_norm", "evidence"]].rename(columns={"evidence": "evidence_fallback"}),
        on="claim_norm",
        how="left",
    )
    merged = merged.drop_duplicates(subset=["claim_norm"], keep="first").reset_index(drop=True)

    merged["veracity_label"] = merged["claim_label"].apply(normalize_label)
    merged["ground_truth_ambiguous"] = merged["veracity_label"].eq("NOT ENOUGH INFO")
    merged["context"] = ""
    merged["dataset"] = merged.get("dataset", "covidfact").fillna("covidfact")
    merged["split"] = merged.get("split", "full").fillna("full")

    def build_items(row: pd.Series) -> list[dict[str, str]]:
        primary = parse_evidence_map(row.get("evidence"))
        if not primary:
            primary = parse_evidence_map(row.get("evidence_fallback"))
        return evidence_map_to_items(primary, evidence_cap)

    merged["evidence_items"] = merged.apply(build_items, axis=1)
    merged["evidence_json"] = merged["evidence_items"].apply(lambda x: json.dumps(x, ensure_ascii=False))
    merged["n_evidence_used"] = merged["evidence_items"].apply(len)

    cols = [
        "claim_id",
        "claim",
        "context",
        "veracity_label",
        "ground_truth_ambiguous",
        "veracity_score",
        "analysis_text",
        "evidence_json",
        "n_evidence_used",
        "dataset",
        "split",
    ]
    merged = merged[cols].copy()

    if n_total < len(merged):
        counts = merged["veracity_label"].value_counts(dropna=False)
        targets = allocate_stratified_counts(counts, n_total)
        chunks = []
        for label, target in targets.items():
            pool = merged[merged["veracity_label"] == label]
            take = min(target, len(pool))
            if take > 0:
                chunks.append(pool.sample(n=take, random_state=seed))
        sampled = pd.concat(chunks, ignore_index=True)
        if len(sampled) < n_total:
            remaining = merged[~merged["claim_id"].isin(sampled["claim_id"])]
            need = n_total - len(sampled)
            if need > 0 and len(remaining) > 0:
                sampled = pd.concat(
                    [sampled, remaining.sample(n=min(need, len(remaining)), random_state=seed)],
                    ignore_index=True,
                )
        merged = sampled.sort_values("claim_id").reset_index(drop=True)

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    merged.to_csv(out_csv, index=False)
    return merged


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--claim-csv", type=Path, default=DEFAULT_CLAIM_CSV)
    parser.add_argument("--evidence-csv", type=Path, default=DEFAULT_EVIDENCE_CSV)
    parser.add_argument("--veracity-csv", type=Path, default=DEFAULT_VERACITY_CSV)
    parser.add_argument("--out-csv", type=Path, default=DEFAULT_OUT_CSV)
    parser.add_argument("--n-total", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--evidence-cap", type=int, default=5)
    args = parser.parse_args()

    if args.n_total <= 0:
        raise SystemExit("--n-total must be > 0")
    if args.evidence_cap <= 0:
        raise SystemExit("--evidence-cap must be > 0")

    sample = build_sample(
        claim_csv=args.claim_csv,
        evidence_csv=args.evidence_csv,
        veracity_csv=args.veracity_csv,
        out_csv=args.out_csv,
        n_total=args.n_total,
        seed=args.seed,
        evidence_cap=args.evidence_cap,
    )

    print(f"Wrote sample: {args.out_csv}")
    print(f"Rows: {len(sample)}")
    print("Label counts:")
    print(sample["veracity_label"].value_counts(dropna=False).to_string())
    print("Missing analysis_text rows:", int(sample["analysis_text"].isna().sum()))


if __name__ == "__main__":
    main()
