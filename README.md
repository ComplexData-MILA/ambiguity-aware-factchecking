# Ambiguity-Aware Factchecking

## Dataset slice

The working slice is stored at `data/misinfo_dataset_slice.jsonl` and contains 100 cleaned English claims.

It was created from the master `ComplexDataLab/Misinfo_Datasets` collection using these filters:

- dataset sources: `liar_new`, `verite`, `coaid`
- veracity labels restricted to `true` or `false`
- English-language claims only
- claim text cleaned to remove HTML tags, URLs, emojis, and extra whitespace
- claims that reference images, photos, video, screenshots, diagrams, maps, or charts are excluded
- incomplete or placeholder claims containing ellipsis or bracketed placeholders are excluded

A separate FEVER-based slice can be created with the `fever` config to produce standalone text claims. That slice can include `unknown` veracity examples if you want to support ambiguity/NEI analysis.

## Metric definitions

### Temporal underspecification

For each claim, the code computes:

- `time_dependence` (D_time): 0.0–1.0 score indicating how much the claim depends on a time anchor or time-sensitive context
- `temporal_specification` (M_time): 0.0–1.0 score indicating how explicit the temporal anchor is
- `temporal_underspecification`: computed as `D_time * (1 - M_time)`

A high underspecification score means the claim is time-dependent but lacks a clear temporal anchor.

### Geographic underspecification

For each claim, the code computes:

- `geo_dependence` (D_geo): 0.0–1.0 score indicating how much the claim depends on location or jurisdiction
- `geographic_specification` (M_geo): 0.0–1.0 score indicating how explicit the geographic anchor is
- `geographic_underspecification`: computed as `D_geo * (1 - M_geo)`

A high geographic underspecification score means the claim is location-sensitive but lacks a precise geographic reference.

## Implementation details

- Code is implemented in:
  - `src/input_layer/specification/temporal_underspecification.py`
  - `src/input_layer/specification/geographic_underspecification.py`
- Both modules use:
  - heuristic anchors for explicit/vague indicators
  - a local Ollama judge at `http://localhost:11434/api/chat`
  - a fallback to heuristic scoring when Ollama is unreachable
- The local Ollama model is configured by default as `llama3.1:1b`, but can be overridden with `OLLAMA_MODEL`.

## How to run

Run the temporal scorer:

```bash
python src/input_layer/specification/temporal_underspecification.py \
  --input data/misinfo_dataset_slice.jsonl \
  --output data/misinfo_dataset_temporal_scores_llm.jsonl \
  --use-llm
```

Run the geographic scorer:

```bash
python src/input_layer/specification/geographic_underspecification.py \
  --input data/misinfo_dataset_slice.jsonl \
  --output data/misinfo_dataset_geographic_scores_llm.jsonl \
  --use-llm
```

Extract a FEVER-only claim slice with clean standalone text claims:

```bash
python scripts/extract_misinfo_slice.py \
  --dataset-config fever \
  --allow-unknown \
  --size 100 \
  --output data/fever_claims_slice.jsonl
```

To disable Ollama judge and use heuristic scoring only, add `--no-llm`.

If your local Ollama deployment uses a different model name, set:

```bash
export OLLAMA_MODEL=llama3.1:latest
```

or run the scorer with:

```bash
OLLAMA_MODEL=llama3.1:latest python src/input_layer/specification/temporal_underspecification.py \
  --input data/misinfo_dataset_slice.jsonl \
  --output data/misinfo_dataset_temporal_scores_llm.jsonl \
  --use-llm
```

## Current results

- `data/misinfo_dataset_temporal_scores_llm.jsonl`: 100 scored claims, average `temporal_underspecification` = 0.04
- `data/misinfo_dataset_geographic_scores_llm.jsonl`: 100 scored claims, average `geographic_underspecification` = 0.08
- During the most recent run, the local Ollama endpoint was not reachable, so all scored rows used heuristic fallback (`used_llm = false`).

