#!/usr/bin/env python3
"""Prepare SciNLP relation-bearing sentences for the ambiguity/veracity pipeline.

The SciNLP split files in ``data/scinlp/`` are line-delimited JSON documents,
where each line contains one paper with tokenized sentences, NER spans, and
relation annotations. This script converts every sentence that contains at least
one annotated relation into a claim-style JSONL row that can be used with:

- ``scripts/claim_ambiguity.py``
- ``scripts/run_veracity_daily.py``

Each output row keeps the natural-language sentence in ``claim`` and also
includes ``context`` with the paper title and relation summaries, which can be
passed to ``run_veracity_daily.py --context-column context``.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any, Sequence


def load_records(path: Path) -> list[dict[str, Any]]:
    lines = [line for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not lines:
        return []

    try:
        records = [json.loads(line) for line in lines]
    except json.JSONDecodeError:
        parsed = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(parsed, list):
            records = parsed
        elif isinstance(parsed, dict):
            records = parsed.get("data", [parsed])
        else:
            raise ValueError(f"Unsupported JSON structure in {path}")

    if not all(isinstance(record, dict) for record in records):
        raise ValueError(f"Expected every record in {path} to be a JSON object.")
    return records


def infer_split(path: Path) -> str:
    stem = path.stem.lower()
    if stem in {"train", "dev", "test", "validation"}:
        return stem
    return "unknown"


def normalize_sentence_lists(sentences: Sequence[Any], annotations: Any) -> list[list[Any]]:
    annotation_lists = list(annotations or [])
    if len(annotation_lists) < len(sentences):
        annotation_lists.extend([] for _ in range(len(sentences) - len(annotation_lists)))
    if len(annotation_lists) > len(sentences):
        annotation_lists = annotation_lists[: len(sentences)]
    return [list(items or []) for items in annotation_lists]


def detokenize(tokens: Sequence[Any]) -> str:
    text = " ".join(str(token) for token in tokens if str(token).strip())
    if not text:
        return ""

    text = text.replace("``", '"').replace("''", '"')
    text = re.sub(r"\s+([,.;:!?%)\]\}])", r"\1", text)
    text = re.sub(r"([(\[\{])\s+", r"\1", text)
    text = re.sub(r"\s+(n't|'s|'re|'ve|'ll|'d|'m)\b", r"\1", text)
    text = re.sub(r"\b(can)\s+not\b", r"\1 not", text)
    text = re.sub(r"\s+/\s+", "/", text)
    text = re.sub(r"\s*-\s*", "-", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def flatten_tokens(sentences: Sequence[Sequence[Any]]) -> list[str]:
    return [str(token) for sentence in sentences for token in sentence]


def span_text(tokens: Sequence[str], start: Any, end: Any) -> str | None:
    if not isinstance(start, int) or not isinstance(end, int):
        return None
    if start < 0 or end < start or end >= len(tokens):
        return None
    return detokenize(tokens[start : end + 1]) or None


def relation_items_for_sentence(flat_tokens: Sequence[str], relations: Sequence[Any]) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    for relation in relations:
        if not isinstance(relation, (list, tuple)) or len(relation) < 5:
            continue
        head_start, head_end, tail_start, tail_end, relation_type = relation[:5]
        items.append(
            {
                "head_text": span_text(flat_tokens, head_start, head_end),
                "relation_type": str(relation_type),
                "tail_text": span_text(flat_tokens, tail_start, tail_end),
                "head_start": head_start,
                "head_end": head_end,
                "tail_start": tail_start,
                "tail_end": tail_end,
            }
        )
    return items


def build_context(
    *,
    paper_title: str,
    doc_key: str,
    sentence_number: int,
    relation_items: Sequence[dict[str, Any]],
) -> str:
    relation_summaries: list[str] = []
    for item in relation_items[:10]:
        head = item.get("head_text") or "[missing head]"
        relation_type = item.get("relation_type") or "relatedTo"
        tail = item.get("tail_text") or "[missing tail]"
        relation_summaries.append(f"{head} {relation_type} {tail}")

    parts = [
        f"Paper title: {paper_title}" if paper_title else "",
        f"Document key: {doc_key}" if doc_key else "",
        f"Sentence number: {sentence_number}",
        f"Annotated relations: {'; '.join(relation_summaries)}" if relation_summaries else "",
    ]
    return "\n".join(part for part in parts if part)


def default_output_path(input_path: Path) -> Path:
    return input_path.with_name(f"scinlp_{input_path.stem.lower()}_claims.jsonl")


def default_stats_path(output_path: Path) -> Path:
    return output_path.with_name(f"{output_path.stem}_stats.json")


def summarize_and_extract(
    *,
    records: Sequence[dict[str, Any]],
    dataset: str,
    split: str,
    dedupe_claims: bool,
    min_words: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    relation_type_counts: Counter[str] = Counter()
    entity_type_counts: Counter[str] = Counter()
    seen_relation_sentences: set[str] = set()
    seen_output_claims: set[str] = set()
    emitted_claims: set[str] = set()
    rows: list[dict[str, Any]] = []

    stats: dict[str, Any] = {
        "dataset": dataset,
        "split": split,
        "input_documents": 0,
        "documents_with_relations": 0,
        "input_sentences": 0,
        "input_sentences_with_relations": 0,
        "input_relations": 0,
        "output_claims": 0,
        "output_unique_claims": 0,
        "duplicate_claims_skipped": 0,
        "too_short_claims_skipped": 0,
        "avg_claim_words": 0.0,
        "min_claim_words": 0,
        "max_claim_words": 0,
    }

    claim_word_lengths: list[int] = []
    claim_index = 0

    for record in records:
        stats["input_documents"] += 1

        doc_key = str(record.get("doc_key") or "")
        sentences_raw = list(record.get("sentences") or [])
        sentences = [[str(token) for token in sentence] for sentence in sentences_raw if isinstance(sentence, list)]
        ner = normalize_sentence_lists(sentences, record.get("ner"))
        relations = normalize_sentence_lists(sentences, record.get("relations"))
        flat_tokens = flatten_tokens(sentences)
        paper_title = detokenize(sentences[0]) if sentences else ""

        doc_has_relations = False

        for sentence_number, (tokens, sentence_ner, sentence_relations) in enumerate(zip(sentences, ner, relations), start=1):
            stats["input_sentences"] += 1

            for entity in sentence_ner:
                if isinstance(entity, (list, tuple)) and len(entity) >= 3:
                    entity_type_counts[str(entity[2])] += 1

            if not sentence_relations:
                continue

            doc_has_relations = True
            stats["input_sentences_with_relations"] += 1
            stats["input_relations"] += len(sentence_relations)

            claim_text = detokenize(tokens)
            claim_key = claim_text.casefold()
            seen_relation_sentences.add(claim_key)

            relation_items = relation_items_for_sentence(flat_tokens, sentence_relations)
            for item in relation_items:
                relation_type_counts[str(item["relation_type"])] += 1

            if not claim_text:
                continue
            if len(claim_text.split()) < min_words:
                stats["too_short_claims_skipped"] += 1
                continue
            if dedupe_claims and claim_key in emitted_claims:
                stats["duplicate_claims_skipped"] += 1
                continue

            emitted_claims.add(claim_key)
            seen_output_claims.add(claim_key)
            claim_word_lengths.append(len(claim_text.split()))
            claim_index += 1

            rows.append(
                {
                    "id": f"{dataset}_{split}_{claim_index:06d}",
                    "claim": claim_text,
                    "context": build_context(
                        paper_title=paper_title,
                        doc_key=doc_key,
                        sentence_number=sentence_number,
                        relation_items=relation_items,
                    ),
                    "veracity": "unknown",
                    "label": "unknown",
                    "dataset": dataset,
                    "split": split,
                    "language": "english",
                    "doc_key": doc_key,
                    "paper_title": paper_title,
                    "sentence_number": sentence_number,
                    "relation_count": len(relation_items),
                    "relation_types": sorted({str(item["relation_type"]) for item in relation_items}),
                    "relations": relation_items,
                }
            )

        if doc_has_relations:
            stats["documents_with_relations"] += 1

    stats["documents_without_relations"] = stats["input_documents"] - stats["documents_with_relations"]
    stats["input_unique_relation_sentences"] = len(seen_relation_sentences)
    stats["output_claims"] = len(rows)
    stats["output_unique_claims"] = len(seen_output_claims)

    if claim_word_lengths:
        stats["avg_claim_words"] = round(sum(claim_word_lengths) / len(claim_word_lengths), 2)
        stats["min_claim_words"] = min(claim_word_lengths)
        stats["max_claim_words"] = max(claim_word_lengths)

    stats["relation_type_counts"] = dict(sorted(relation_type_counts.items(), key=lambda item: (-item[1], item[0])))
    stats["entity_type_counts"] = dict(sorted(entity_type_counts.items(), key=lambda item: (-item[1], item[0])))
    return rows, stats


def write_jsonl(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
        handle.write("\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Convert SciNLP documents into claim JSONL rows.")
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/scinlp/train.json"),
        help="SciNLP split file to convert.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output JSONL path. Default: data/scinlp/scinlp_<split>_claims.jsonl",
    )
    parser.add_argument(
        "--stats-output",
        type=Path,
        default=None,
        help="Optional JSON path for dataset summary stats.",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default="scinlp",
        help="Dataset name to write into the output rows.",
    )
    parser.add_argument(
        "--split",
        type=str,
        default=None,
        help="Split label to write into the output rows. Default: infer from the input filename.",
    )
    parser.add_argument(
        "--dedupe-claims",
        action="store_true",
        help="Keep only the first occurrence of an exact duplicate claim sentence.",
    )
    parser.add_argument(
        "--min-words",
        type=int,
        default=5,
        help="Skip extracted claims shorter than this many whitespace-separated words.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    input_path = args.input
    output_path = args.output or default_output_path(input_path)
    stats_output_path = args.stats_output or default_stats_path(output_path)
    split = args.split or infer_split(input_path)

    records = load_records(input_path)
    rows, stats = summarize_and_extract(
        records=records,
        dataset=args.dataset,
        split=split,
        dedupe_claims=args.dedupe_claims,
        min_words=args.min_words,
    )

    stats["input_path"] = str(input_path)
    stats["output_path"] = str(output_path)
    stats["stats_output_path"] = str(stats_output_path)
    stats["dedupe_claims"] = bool(args.dedupe_claims)
    stats["min_words"] = int(args.min_words)

    write_jsonl(output_path, rows)
    write_json(stats_output_path, stats)

    print(f"Saved {stats['output_claims']} claim rows to {output_path}")
    print(f"Saved stats to {stats_output_path}")
    print(
        "Summary: "
        f"{stats['input_documents']} docs, "
        f"{stats['input_sentences']} sentences, "
        f"{stats['input_sentences_with_relations']} relation-bearing sentences, "
        f"{stats['input_relations']} relations."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
