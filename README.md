# Ambiguity-Aware Factchecking

This repository implements ambiguity-aware factchecking metrics: claim-side specification and semantics, properties of retrieved evidence, and checks on verifier outputs (grounding and reasoning). Several components call a local [Ollama](https://ollama.com) HTTP API (`POST /api/chat`); specification scorers can fall back to heuristics when Ollama is unavailable.

**Contributions**

- **Specification (temporal and geographic underspecification):** colleagues — `src/input_layer/specification/`.
- **Evidence, semantic ambiguity, output grounding, and reasoning failures (my work):** `src/input_layer/evidence/`, `src/input_layer/semantic/`, `src/output_layer/grounding/`, and `src/output_layer/reasoning/`.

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

### Evidence-side ambiguity (`src/input_layer/evidence/`)

These metrics describe the *evidence set* available to a verifier (for example RAG retrieval), not end-to-end truth.

- **Contradiction** (`evidence_contradiction.py`): counts support vs. contradict vs. unrelated labels and computes an evidence contradiction score (EC) and optional pairwise conflict ratio. Pre-labeled evidence is supported; an Ollama relation judge (`judge_relation_with_ollama`, `compute_evidence_contradiction_with_ollama`) can label chunks as SUPPORT / CONTRADICT / UNRELATED.
- **Gaps** (`evidence_gaps.py`): buckets missingness by number of evidence items (critical → low) and flags when the model is forced to guess.
- **Timeliness** (`evidence_timeliness.py`): compares each item’s `evidence_date` to a `reference_date` / `query_date`, computes stale fraction and mean age gap, and maps to a qualitative ambiguity level (default stale threshold: 365 days).

### Semantic ambiguity (`src/input_layer/semantic/`)

- **Vagueness** (`vagueness.py`): lexicon-driven scan using `src/input_layer/semantic/data/vague_lexicon.json` (VA/VG/VD/VC-style buckets); returns hit counts, density per 100 words, and a normalized score in `[0, 1]`.
- **Lexical polysemy** (`lexical_polysemy.py`): content-word candidates (spaCy when installed, otherwise regex/stopword heuristics) plus an Ollama JSON step listing polysemous lemmas and senses; produces a claim-level ambiguity ratio and per-term structure.

### Output grounding (`src/output_layer/grounding/`)

- **False attribution / phantom citations** (`false_attribution.py`): for each citation, an Ollama judge checks whether the cited evidence supports the attributed sentences; aggregates a phantom citation rate \(\Phi_{\mathrm{fa}}\). Citations may be supplied explicitly or extracted from `model_output`.
- **Task instruction ambiguity** (`instruction_ambuguity.py`): compares system output `o` to a verification protocol `p` (required fields, JSON shape, admissible verdict labels); Ollama returns \(\Phi_{ti} \in \{0, 1\}\) for non-compliance.

### Output reasoning failures (`src/output_layer/reasoning/`)

Each file exposes Ollama judges that return binary failure indicators (and small demos under `if __name__ == "__main__"`):

- **Evidence reasoning failure** (`evidence_reasoning_failure.py`): \(\Phi_{er}\) — failure to integrate multiple evidence items in stated reasoning `R` given evidence `E`.
- **Ambiguity-awareness failure** (`ambuguity_awarness_failure.py`): abstention on ambiguous claims; aggregates abstention recall and \(\Phi_{aa} = 1 - AR_{amb}\).
- **Internal contradiction** (`internal_contradiction.py`): \(\Phi_{ic}\) — reasoning inconsistent with itself or with the predicted label \(\hat{y}\).
- **Temporal reasoning failure** (`temporal_reasonoing_failure.py`): \(\Phi_{tr}\) — mishandling of time scope, ordering, or temporal causality given claim, reasoning, and evidence.

## Implementation details

- **Specification** :
  - `src/input_layer/specification/temporal_underspecification.py`
  - `src/input_layer/specification/geographic_underspecification.py`
- **Evidence:** `src/input_layer/evidence/evidence_contradiction.py`, `evidence_gaps.py`, `evidence_timeliness.py`
- **Semantic:** `src/input_layer/semantic/vagueness.py`, `lexical_polysemy.py` (lexicon: `src/input_layer/semantic/data/vague_lexicon.json`)
- **Grounding:** `src/output_layer/grounding/false_attribution.py`, `instruction_ambuguity.py`
- **Reasoning:** `src/output_layer/reasoning/evidence_reasoning_failure.py`, `ambuguity_awarness_failure.py`, `internal_contradiction.py`, `temporal_reasonoing_failure.py`

- **Specification modules** use heuristic anchors, a local Ollama judge at `http://localhost:11434/api/chat`, and heuristic fallback when Ollama is unreachable. They default to model `llama3.1:8b` unless you set `OLLAMA_MODEL`.
- **Evidence, semantic, grounding, and reasoning** modules that call Ollama typically default to `llama3.1:8b` in code; override with `OLLAMA_MODEL` / `OLLAMA_BASE_URL` to match your local setup. Lexical polysemy benefits from optional spaCy (`en_core_web_sm`).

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

### Demos (evidence, semantic, grounding, reasoning)

Each of these runs a small built-in example when executed as a script (requires Ollama where noted):

```bash
python src/input_layer/evidence/evidence_contradiction.py
python src/input_layer/evidence/evidence_gaps.py
python src/input_layer/evidence/evidence_timeliness.py
python src/input_layer/semantic/vagueness.py
python src/input_layer/semantic/lexical_polysemy.py
python src/output_layer/grounding/false_attribution.py
python src/output_layer/grounding/instruction_ambuguity.py
python src/output_layer/reasoning/evidence_reasoning_failure.py
python src/output_layer/reasoning/ambuguity_awarness_failure.py
python src/output_layer/reasoning/internal_contradiction.py
python src/output_layer/reasoning/temporal_reasonoing_failure.py
```

