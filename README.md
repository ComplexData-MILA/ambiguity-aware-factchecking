# Ambiguity-Aware Factchecking

This repository implements ambiguity-aware factchecking metrics: claim-side specification and semantics, properties of retrieved evidence, and checks on verifier outputs (grounding and reasoning). Several components call a local [Ollama](https://ollama.com) HTTP API (`POST /api/chat`); specification scorers can fall back to heuristics when Ollama is unavailable.

**Contributions**

- **Specification (temporal and geographic underspecification):** colleagues — `src/input_layer/specification/`.
- **Evidence, semantic ambiguity, output grounding, and reasoning failures (my work):** `src/input_layer/evidence/`, `src/input_layer/semantic/`, `src/output_layer/grounding/`, and `src/output_layer/reasoning/`.

## Repository layout

```
data/                                # input slices and per-claim metric CSVs
  fever_claims_slice.jsonl              # 100-claim FEVER slice (legacy)
  fever_claims_slice_300.jsonl          # 300-claim FEVER slice (current)
  experiments/                       # raw per-claim metric outputs (inputs to analysis)
    fever_claims_slice_300_claim_ambiguity.csv
    fever_claims_slice_300_evidence_ambiguity.csv
    fever_claims_slice_300_grounding_ambiguity.csv
    fever_claims_slice_300_reasoning_ambiguity.csv
    fever_claims_slice_300_scores_evidence.csv
results/                             # outputs of the two-axis stratified analysis
  merged_per_claim.csv
  intrinsic_ambiguity_summary.csv
  accuracy_by_{claim,evidence}_stratum.csv
  joint_stratum_grid.csv
  output_failures_by_{claim,evidence}_stratum.csv
  low_vs_high_tests_{claim,evidence}.csv
  correlation_7x7.csv
  summary_report.md                  # narrative rollup of every number used in the paper
src/                                 # metric implementations
  input_layer/{specification,semantic,evidence}/
  output_layer/{grounding,reasoning}/
scripts/                             # entry points
  extract_misinfo_slice.py              # build a FEVER claim slice
  claim_ambiguity.py                    # score claim-side ambiguity (4 dims) on a slice
  experiments/analyze_ambiguity_with_evidence.py   # two-axis stratified analysis
```

## Dataset slices

All slices share one JSONL schema (one claim per line):

```json
{"claim": "...", "veracity": "true|false|unknown", "label": "SUPPORTS|REFUTES|...",
 "dataset": "...", "language": null, "source_url": null, "fact_check_url": null, "split": "train"}
```

The original working slice is `data/fever_claims_slice_300.jsonl` (300 FEVER claims: 162 SUPPORTS, 56 REFUTES, 82 NOT ENOUGH INFO); a 100-claim `data/fever_claims_slice.jsonl` is kept for quick iteration.

**Full per-dataset slices** (all valid claims across train/validation/test, deduped by claim text), all drawn from the master `ComplexDataLab/Misinfo_Datasets` collection:

- `data/fever_claims_full.jsonl` — full FEVER (`fever` config, `unknown`/NEI claims included).
- `data/covidfact_claims_full.jsonl` — COVID-Fact biomedical/scientific claims (`covidfact` config; SUPPORTED/REFUTED), the SciFact-style scientific set.
- `data/faviq_claims_full.jsonl` — FaVIQ claims derived from ambiguous questions (`faviq` config), directly relevant to the ambiguity-aware theme.

The slice extractor (`scripts/extract_misinfo_slice.py`) selects any config in the collection:

- The default `misinfo` config draws from `liar_new`, `verite`, `coaid` (English claims with `true`/`false` veracity; cleaned to remove HTML, URLs, emoji, image/chart references, and ellipsis/bracket placeholders).
- Any named config (`fever`, `covidfact`, `faviq`, `climate_fever`, `feverous`, …) produces standalone text claims for that source; `--allow-unknown` keeps `unknown`/NEI veracity examples for ambiguity analysis.
- `--size all` extracts every valid example (no cap); pass an integer for a fixed-size slice. Exact-duplicate claims are dropped unless `--no-dedupe` is set.

Build commands for the full slices:

```bash
python scripts/extract_misinfo_slice.py --dataset-config fever     --allow-unknown --size all --output data/fever_claims_full.jsonl
python scripts/extract_misinfo_slice.py --dataset-config covidfact                 --size all --output data/covidfact_claims_full.jsonl
python scripts/extract_misinfo_slice.py --dataset-config faviq                     --size all --output data/faviq_claims_full.jsonl
```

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

### End-to-end experimental pipeline

The two-axis stratified analysis in the paper is reproduced in three steps:

1. **Build a claim slice** (only needed if you want to regenerate from scratch; a 300-claim FEVER slice is already committed at `data/fever_claims_slice_300.jsonl`):

   ```bash
   python scripts/extract_misinfo_slice.py \
     --dataset-config fever \
     --allow-unknown \
     --size 300 \
     --output data/fever_claims_slice_300.jsonl
   ```

2. **Score per-claim ambiguity dimensions.** Claim-side metrics (polysemy, vagueness, temporal, geographic) are produced by `claim_ambiguity.py`; evidence-side and output-side metrics are produced by the per-metric modules under `src/input_layer/evidence/` and `src/output_layer/`. All write to `data/experiments/`:

   ```bash
   python scripts/claim_ambiguity.py \
     --input data/fever_claims_slice_300.jsonl \
     --output data/experiments/fever_claims_slice_300_claim_ambiguity.csv
   ```

   The repo ships with the resulting per-claim CSVs already populated.

   For larger FEVER runs, `claim_ambiguity.py` now supports:

   - `--sample N` to work on a subset before committing to the full dataset
   - `--sample-strategy nested` so a 15k sample is a true subset of a later 30k sample when you keep the same seed
   - `--save-every N` for periodic in-place checkpointing to the same CSV
   - `--reuse-from old.csv` to seed a new larger output file from an older smaller run without recomputing overlapping claims
   - `--jobs N` to score multiple claims concurrently against a running local Ollama server
   - `--polysemy-max-attempts N` to retry transient/invalid Ollama polysemy responses before treating them as true errors
   - `--polysemy-timeout-s SECONDS` to give especially slow polysemy calls more time without changing the rest of the run

   Example: run and save a resumable 15k FEVER subset:

   ```bash
   python scripts/claim_ambiguity.py \
     --input data/fever_claims_full.jsonl \
     --output data/experiments/fever_full/claim_ambiguity_15k.csv \
     --sample 15000 \
     --seed 42 \
     --sample-strategy nested \
     --jobs 2 \
     --polysemy-max-attempts 3 \
     --save-every 25 \
     --log-every 100
   ```

   Re-running the same command resumes from the existing CSV.

   Example: run the full COVID-Fact slice with resumable checkpoints:

   ```bash
   python scripts/claim_ambiguity.py \
     --input data/covidfact_claims_full.jsonl \
     --output data/experiments/covidfact/claim_ambiguity_full.csv \
     --jobs 4 \
     --polysemy-max-attempts 3 \
     --save-every 25 \
     --log-every 100
   ```

   Example: grow from the completed 15k run into a separate 30k file:

   ```bash
   python scripts/claim_ambiguity.py \
     --input data/fever_claims_full.jsonl \
     --output data/experiments/fever_full/claim_ambiguity_30k.csv \
     --sample 30000 \
     --seed 42 \
     --sample-strategy nested \
     --reuse-from data/experiments/fever_full/claim_ambiguity_15k.csv \
     --jobs 2 \
     --polysemy-max-attempts 3 \
     --save-every 25 \
     --log-every 100
   ```

   `--jobs 2` is a conservative starting point for a local `llama3.1:8b` Ollama setup; if your machine and Ollama server are keeping up comfortably, you can try `--jobs 4`.

   After a run finishes, you can patch only selected rows and selected fields in the existing CSV with `--repair-output`. This is useful when you want to rerun only `polysemy`, only `temporal`, or a small list of claims instead of recomputing the whole file again.

   During normal CSV runs, the script also records LLM/fallback problem rows in a single sidecar file next to the output, for example:

   ```text
   data/experiments/fever_full/claim_ambiguity_15k_invalid_claims.jsonl
   ```

   Each sidecar entry includes the exact CSV `row_number` when available, so repair mode can target the real failing rows instead of broad warning windows. Polysemy calls are also retried automatically first; a row is logged here only if all retry attempts still fail, and the sidecar preserves compact failure details such as the failure stage and a response/content preview for debugging.

   If you want to rerun all invalid cases for a field, you can use that sidecar directly.

   Example: rerun `polysemy` for every claim that was recorded as invalid in the sidecar:

   ```bash
   python scripts/claim_ambiguity.py \
     --output data/experiments/fever_full/claim_ambiguity_15k.csv \
     --repair-output \
     --repair-invalid \
     --rerun-fields polysemy \
     --jobs 1 \
     --log-every 25
   ```

   Example: rerun only `polysemy` for a list of claims saved one-per-line in `rerun_claims.txt`:

   ```bash
   python scripts/claim_ambiguity.py \
     --output data/experiments/fever_full/claim_ambiguity_15k.csv \
     --repair-output \
     --rerun-fields polysemy \
     --claims-file rerun_claims.txt \
     --jobs 1 \
     --log-every 25
   ```

   Example: rerun both `temporal` and `geo` for one specific claim:

   ```bash
   python scripts/claim_ambiguity.py \
     --output data/experiments/fever_full/claim_ambiguity_15k.csv \
     --repair-output \
     --rerun-fields temporal geo \
     --claim "Hong Kong keeps up its independent executive, legislative, and judiciary powers." \
     --jobs 1
   ```

   Example: rerun `polysemy` for two specific CSV rows (1-based, excluding the header row):

   ```bash
   python scripts/claim_ambiguity.py \
     --output data/experiments/fever_full/claim_ambiguity_15k.csv \
     --repair-output \
     --rerun-fields polysemy \
     --row-number 3142 \
     --row-number 8821 \
     --jobs 1
   ```

   If one stubborn row needs a longer polysemy timeout, you can repair just that row without touching the rest of the CSV:

   ```bash
   python scripts/claim_ambiguity.py \
     --output data/experiments/covidfact/claim_ambiguity_full.csv \
     --repair-output \
     --rerun-fields polysemy \
     --row-number 2723 \
     --polysemy-timeout-s 180 \
     --jobs 1
   ```

   The repair mode rewrites the CSV atomically at the end to patch those rows in place, but it recomputes only the selected claims and selected fields.

3. **Run the two-axis stratified analysis.** This consumes the per-claim CSVs and writes the full set of analysis artifacts (tables, joint grid, correlation matrix, summary report) into `results/`:

   ```bash
   python scripts/experiments/analyze_ambiguity_with_evidence.py
   ```

### Running individual scorers

Run the temporal scorer directly:

```bash
python src/input_layer/specification/temporal_underspecification.py \
  --input data/fever_claims_slice_300.jsonl \
  --output data/fever_claims_slice_300_temporal_scores.jsonl \
  --use-llm
```

Run the geographic scorer directly:

```bash
python src/input_layer/specification/geographic_underspecification.py \
  --input data/fever_claims_slice_300.jsonl \
  --output data/fever_claims_slice_300_geographic_scores.jsonl \
  --use-llm
```

To disable Ollama judges and use heuristic scoring only, add `--no-llm`.

If your local Ollama deployment uses a different model name, set:

```bash
export OLLAMA_MODEL=llama3.1:latest
```

or pass it inline:

```bash
OLLAMA_MODEL=llama3.1:latest python src/input_layer/specification/temporal_underspecification.py \
  --input data/fever_claims_slice_300.jsonl \
  --output data/fever_claims_slice_300_temporal_scores.jsonl \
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
