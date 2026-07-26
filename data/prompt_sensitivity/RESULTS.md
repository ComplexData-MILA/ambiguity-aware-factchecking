# Prompt-sensitivity test — final variant set

Tests whether the 9 LLM-judge ambiguity metrics (2 grounding, 4 reasoning, 3
claim/intrinsic) are robust to judge-instruction *phrasing*, holding model
(`llama3.1:8b`) and all data inputs fixed. Runs on `sample_100.csv` (repo
root) — a 100-claim subset of the CovidFact veracity run, reusing its
existing `veracity_score`/`analysis_text`/`evidence_json` as-is.

Originally 4 prompt variants per metric (v1 = verbatim original pipeline
instruction, v2–v4 = rephrasings preserving identical logic/schema/criteria —
only wording/structure changed). Each metric's `PROMPT_VARIANTS` has now been
**pruned to its best-agreeing 3 of 4**, selected by the statistic that
actually fits its output type:

- **Binary metrics** (single 0/1 LLM vote per claim): **Fleiss' kappa** across
  all C(4,3) trios of variants; kept the trio maximizing kappa.
- **Continuous metrics** (derived score — product of two floats, or a ratio):
  **ICC(2,1)** (two-way random effects, absolute agreement, single rater)
  across all C(4,3) trios; kept the trio maximizing ICC. ICC was used instead
  of Pearson correlation because Pearson ignores systematic level offsets
  between variants (two variants can correlate perfectly while one is always
  double the other) — ICC penalizes that.

## What each metric's judge actually outputs

| Metric | Kind | Raw LLM output | Final score |
|---|---|---|---|
| `instruction_ambiguity` | binary | `{"phi_ti": 0\|1}` | direct |
| `ambiguity_awareness_failure` | binary | `{"alpha": 0\|1}` | `1 - alpha` |
| `evidence_reasoning_failure` | binary | `{"phi_er": 0\|1}` | direct |
| `internal_contradiction` | binary | `{"phi_ic": 0\|1}` | direct |
| `temporal_reasoning_failure` | binary | `{"phi_tr": 0\|1}` | direct |
| `geographic_underspecification` | continuous | two floats `D_geo, M_geo` | `D_geo * (1 - M_geo)` |
| `temporal_underspecification` | continuous | two floats `D_time, M_time` | `D_time * (1 - M_time)` |
| `lexical_polysemy` | continuous | list of ambiguous lemmas | `len(lemmas) / word_count` |
| `false_attribution` | continuous | one `{"supports_any": bool}` per citation | `phantom_count / n_citations` |

## Final variant set per metric (100 claims, llama3.1:8b)

| Metric | Kind | Statistic | Best-3 score | All-4 score | Kept (new order) | Dropped (original) |
|---|---|---|---|---|---|---|
| instruction_ambiguity | binary | Fleiss' kappa | **0.051** | 0.032 | v1, v2, v3 | v4 (question-first) |
| temporal_underspecification | continuous | ICC(2,1) | **0.549** | 0.304 | v1, v2, v3 | v4 (question-first) |
| geographic_underspecification | continuous | ICC(2,1) | **0.569** | 0.227 | v1, v2, v4→v3 | v3 (checklist) |
| evidence_reasoning_failure | binary | Fleiss' kappa | 0.611 | 0.519 | v1, v2, v4→v3 | v3 (checklist) |
| ambiguity_awareness_failure | binary | Fleiss' kappa | 0.618 | 0.540 | v1, v3→v2, v4→v3 | v2 (paragraph) |
| temporal_reasoning_failure | binary | Fleiss' kappa | 0.664 | 0.615 | v1, v3→v2, v4→v3 | v2 (paragraph) |
| lexical_polysemy | continuous | ICC(2,1) | 0.744 | 0.696 | v1, v2, v3 | v4 (question-first) |
| internal_contradiction | binary | Fleiss' kappa | 0.740 | 0.559 | v2→v1, v3→v2, v4→v3 | v1 (original) |
| false_attribution | continuous | ICC(2,1) | 0.771 | 0.730 | v2→v1, v3→v2, v4→v3 | v1 (original) |

Sorted worst → best. Interpretation (Landis & Koch 1977 bands, conventionally
applied to both kappa and ICC): <0 poor, 0–.20 slight, .21–.40 fair, .41–.60
moderate, .61–.80 substantial, .81–1.0 almost perfect.

**Three metrics remain below the 0.61 ("substantial") target even at their
best 3:**
- `instruction_ambiguity` (0.051) — not a wording problem. See below.
- `temporal_underspecification` (0.549) and `geographic_underspecification`
  (0.569) — real prompt sensitivity (mean per-claim range across variants was
  0.49–0.65 on a 0–1 scale even before pruning), not a scoring artifact.

## Known unresolved issue: `instruction_ambiguity`

Diagnosed cause (not fixed by prompt wording): this metric's test harness
constructs `SYSTEM OUTPUT` deterministically from each row's already-valid
`veracity_score`/`analysis_text`, so **100/100 constructed system outputs are
protocol-compliant by construction** (verified: `_system_output_from_row`
always produces valid JSON with both required fields and a label in [0,100]).
There is no genuine per-claim ground-truth variance for a judge to detect —
the correct answer is `phi_ti=0` for every claim. Base rates confirm this:
v1=23%, v2=83%, v3=29%, v4=91% flagged non-compliant — v2/v4 are hallucinating
non-compliance on claims that are trivially compliant; the wide split is
model bias under a degenerate task, not a real disagreement kappa can fix by
rephrasing. A real fix requires injecting deliberately-broken system outputs
(missing field, invalid JSON, out-of-range label) into the test set so there
is real variance to measure agreement against — pending follow-up.

## Layout

- `data/prompt_sensitivity/scripts/{ollama_common.py, metrics/*.py,
  run_prompt_sensitivity.py, analyze_consistency.py}` — each metric's
  `PROMPT_VARIANTS` now holds only the kept 3.
- `data/prompt_sensitivity/{claim,grounding,reasoning}/*.csv` — raw
  (claim, variant) rows, already filtered/renumbered to the 3 kept variants.
- `data/prompt_sensitivity/{claim,grounding,reasoning}/*_consistency.csv` +
  `summary.json` — regenerated from the filtered CSVs; includes
  `fleiss_kappa` (binary) / `icc_2_1` (continuous) alongside the legacy
  raw-agreement/Pearson numbers.

To rerun/extend: `python3 data/prompt_sensitivity/scripts/run_prompt_sensitivity.py
--metric all --resume` then `analyze_consistency.py`.
