#!/usr/bin/env python3
"""Score temporal and geographic underspecification for a claim dataset.

This runner uses the existing specification scorers and writes labeled JSONL
outputs to a results folder.
"""

from __future__ import annotations

import argparse
import logging
import os
from pathlib import Path

from src.input_layer.specification.geographic_underspecification import evaluate_dataset as evaluate_geographic_dataset
from src.input_layer.specification.temporal_underspecification import evaluate_dataset as evaluate_temporal_dataset


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run temporal and geographic underspecification scoring on a claim JSONL dataset."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/fever_claims_slice.jsonl"),
        help="Input JSONL dataset path.",
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=Path("results"),
        help="Directory for scored output JSONL files.",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=os.environ.get("OLLAMA_MODEL", "llama3.1:8b"),
        help="Ollama model name to use for LLM scoring.",
    )
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--use-llm",
        dest="use_llm",
        action="store_true",
        help="Enable the Ollama judge for scoring (default).",
    )
    group.add_argument(
        "--no-llm",
        dest="use_llm",
        action="store_false",
        help="Disable the Ollama judge and use heuristic scoring only.",
    )
    parser.set_defaults(use_llm=True)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    args.results_dir.mkdir(parents=True, exist_ok=True)

    os.environ["OLLAMA_MODEL"] = args.model

    temporal_output = args.results_dir.joinpath("fever_temporal_scores_llm.jsonl")
    geographic_output = args.results_dir.joinpath("fever_geographic_scores_llm.jsonl")

    logging.info("Scoring temporal underspecification for %s", args.input)
    evaluate_temporal_dataset(args.input, temporal_output, use_llm=args.use_llm)

    logging.info("Scoring geographic underspecification for %s", args.input)
    evaluate_geographic_dataset(args.input, geographic_output, use_llm=args.use_llm)

    logging.info("Finished scoring. Results saved to %s", args.results_dir)


if __name__ == "__main__":
    main()
