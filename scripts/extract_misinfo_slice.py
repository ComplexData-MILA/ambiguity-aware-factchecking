#!/usr/bin/env python3
"""Create a 100-claim English subset of ComplexDataLab/Misinfo_Datasets.

The slice includes entries with non-empty `claim`, a resolved `veracity` label
(only `true` or `false`), and optional `label` metadata. It writes the output as
JSON lines to `data/misinfo_dataset_slice.jsonl` by default.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

from datasets import load_dataset
from langdetect import LangDetectException, detect


VALID_VERACITY = {"true", "false"}
UNKNOWN_VERACITY = {"unknown"}
INVALID_TEXT = {"na", "n/a", "none", "null", ""}
FACT_BASED_DATASETS = {"liar_new", "verite", "coaid"}

URL_OR_HANDLE_PATTERN = re.compile(r"https?://\S+|www\.\S+|@\w+|#\w+|\burl\b", flags=re.IGNORECASE)
HTML_TAG_PATTERN = re.compile(r"<[^>]+>")
EMOJI_PATTERN = re.compile(
    "["
    "\U0001F600-\U0001F64F"
    "\U0001F300-\U0001F5FF"
    "\U0001F680-\U0001F6FF"
    "\U0001F1E0-\U0001F1FF"
    "\U00002700-\U000027BF"
    "\U000024C2-\U0001F251"
    "]+",
    flags=re.UNICODE,
)
QUOTE_CHARS = '"\'“”‘’`'
IMAGE_KEYWORD_PATTERN = re.compile(
    r"\b(?:photograph|photographs|photo|image|picture|video|screenshot|clip|poster|meme|diagram|illustration|map|chart|graph)\b",
    flags=re.IGNORECASE,
)
INCOMPLETE_CLAIM_PATTERN = re.compile(r"\[\s*\.\.\.\s*\]|\.\.\.|…")


def normalize_string(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    if not text or text.lower() in INVALID_TEXT:
        return None
    return text


def clean_claim(text: str) -> str:
    text = HTML_TAG_PATTERN.sub("", text)
    text = URL_OR_HANDLE_PATTERN.sub("", text)
    text = EMOJI_PATTERN.sub("", text)
    text = text.replace("\n", " ").replace("\r", " ")
    text = re.sub(r"[\s]+", " ", text)
    text = text.strip(QUOTE_CHARS + " \t\n\r")
    return text


def is_english_claim(claim: str, language: str | None) -> bool:
    if language is not None:
        language = language.lower()
        if language in {"english", "en", "eng"}:
            return True
        return False

    cleaned = clean_claim(claim)
    if len(cleaned) < 15:
        return False
    if any(tok.startswith("@") or tok.startswith("#") for tok in cleaned.split()):
        return False
    if "http" in cleaned.lower() or "www." in cleaned.lower():
        return False
    if not re.search(r"[A-Za-z]", cleaned):
        return False
    try:
        return detect(cleaned) == "en"
    except LangDetectException:
        return False


def is_fact_based_dataset(dataset_name: str | None) -> bool:
    return dataset_name is not None and dataset_name.lower() in FACT_BASED_DATASETS


def row_is_valid(example: dict[str, Any], dataset_config: str | None = None, allow_unknown: bool = False) -> bool:
    claim_raw = normalize_string(example.get("claim"))
    veracity = normalize_string(example.get("veracity"))
    label = normalize_string(example.get("label"))
    language = normalize_string(example.get("language"))
    dataset_name = normalize_string(example.get("dataset"))

    if claim_raw is None or veracity is None:
        return False
    if allow_unknown:
        if veracity.lower() not in VALID_VERACITY | UNKNOWN_VERACITY:
            return False
    else:
        if veracity.lower() not in VALID_VERACITY:
            return False
    if label is None:
        return False
    if dataset_config is None or dataset_config == "default":
        if not is_fact_based_dataset(dataset_name):
            return False
    else:
        if dataset_name is None or dataset_name.lower() != dataset_config.lower():
            return False
    claim_clean = clean_claim(claim_raw)
    if len(claim_clean) < 20:
        return False
    if IMAGE_KEYWORD_PATTERN.search(claim_clean):
        return False
    if INCOMPLETE_CLAIM_PATTERN.search(claim_clean):
        return False
    if not is_english_claim(claim_clean, language):
        return False
    if any(ch in claim_clean for ch in "<>\n\r"):
        return False
    return True


def extract_slice(
    size: int | None,
    output_path: Path,
    seed: int,
    dataset_config: str = "default",
    allow_unknown: bool = False,
    dedupe: bool = True,
) -> None:
    """Extract valid claims into a JSONL slice.

    If ``size`` is ``None`` the full set of valid examples across all splits is
    written (no cap, no shortfall error); otherwise at most ``size`` rows are kept.
    """
    take_all = size is None
    split_names = ["train", "validation", "test"]
    selected: list[dict[str, Any]] = []
    seen_claims: set[str] = set()

    for split_name in split_names:
        if not take_all and len(selected) >= size:
            break
        if dataset_config == "default":
            ds = load_dataset("ComplexDataLab/Misinfo_Datasets", split=split_name, streaming=True)
        else:
            ds = load_dataset("ComplexDataLab/Misinfo_Datasets", name=dataset_config, split=split_name, streaming=True)
        for example in ds:
            if row_is_valid(example, dataset_config=dataset_config, allow_unknown=allow_unknown):
                claim_raw = normalize_string(example.get("claim"))
                claim_clean = clean_claim(claim_raw or "")
                if dedupe:
                    key = claim_clean.lower()
                    if key in seen_claims:
                        continue
                    seen_claims.add(key)
                selected.append(
                    {
                        "claim": claim_clean,
                        "veracity": normalize_string(example.get("veracity")),
                        "label": normalize_string(example.get("label")),
                        "dataset": normalize_string(example.get("dataset")),
                        "language": normalize_string(example.get("language")),
                        "source_url": normalize_string(example.get("source_url")),
                        "fact_check_url": normalize_string(example.get("fact_check_url")),
                        "split": normalize_string(example.get("split")),
                    }
                )
            if not take_all and len(selected) >= size:
                break

    if not take_all and len(selected) < size:
        raise SystemExit(
            f"Only found {len(selected)} valid examples; consider relaxing the filters or using a larger dataset split."
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as fout:
        for row in selected:
            fout.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(f"Saved {len(selected)} claims to {output_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract a small English slice from Misinfo_Datasets.")
    parser.add_argument(
        "--size",
        type=str,
        default="100",
        help='Number of claims to save, or "all" to extract every valid example across all splits.',
    )
    parser.add_argument(
        "--no-dedupe",
        action="store_true",
        help="Keep claims that are exact (case-insensitive) duplicates of one already saved.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/misinfo_dataset_slice.jsonl"),
        help="Output JSONL file path.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed for stable sampling.")
    parser.add_argument(
        "--dataset-config",
        type=str,
        default="default",
        help="Hugging Face dataset config for ComplexDataLab/Misinfo_Datasets, e.g. fever.",
    )
    parser.add_argument(
        "--allow-unknown",
        action="store_true",
        help="Include examples with unknown veracity labels (for datasets such as FEVER).",
    )
    args = parser.parse_args()

    size: int | None
    if str(args.size).strip().lower() == "all":
        size = None
    else:
        size = int(args.size)

    extract_slice(
        size,
        args.output,
        args.seed,
        dataset_config=args.dataset_config,
        allow_unknown=args.allow_unknown,
        dedupe=not args.no_dedupe,
    )


if __name__ == "__main__":
    main()
