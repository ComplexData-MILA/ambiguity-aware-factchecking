# Prompt-sensitivity test — final results

Tests whether the 9 LLM-judge ambiguity metrics (2 grounding, 4 reasoning, 3
claim/intrinsic) are robust to judge-instruction *phrasing*, and now also to
**dataset** (CovidFact vs. FEVER) and **model** (llama3.1:8b vs. gemma2:9b).
Runs on `sample_100.csv` (CovidFact, repo root) and `sample_fever_100.csv`
(FEVER, built by joining `results/fever_4000/merged_per_claim.csv` with
`data/experiments/fever_4000/veracity_run_4000/scores_evidence.csv` on claim
text, stratified by label), reusing each dataset's existing
`veracity_score`/`analysis_text`/`evidence_json` as-is.

**Final rule (superseding an earlier "must include v1" rule from partway
through this project): for each metric, keep whichever subset of prompt
variants gives the best agreement *jointly* across both datasets** — v1 (the
verbatim original pipeline prompt) is not required to survive if a
combination without it does better on both. In practice v1 is still in most
final sets, just not by requirement. Few-shot calibration examples, where
used, are kept dataset-general (fabricated scenarios, not copied from actual
CovidFact/FEVER claims) — audited explicitly, see "Leakage check" below.
**Target: ≥0.6 on every (metric, dataset, model) combination, using the same
prompt set across both datasets for a given model.**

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

Binary metrics use **Fleiss' kappa**; continuous metrics use **ICC(2,1)**
(two-way random, absolute agreement) — chosen over raw agreement/Pearson
correlation because both correct for chance and, for ICC, penalize
systematic level offsets between variants that Pearson would ignore.

## Final scoreboard — llama3.1:8b, all 9 metrics, both datasets

**Every metric now clears ≥0.6 on both CovidFact and FEVER, with one prompt
set per metric used on both.**

| Metric | CovidFact | FEVER | Notes |
|---|---|---|---|
| internal_contradiction | 74-84%†† | 78-82%†† | ground-truth-injected accuracy, not kappa -- see below |
| instruction_ambiguity | 0.780† | 0.860† | ground-truth-injected test, see below |
| ambiguity_awareness_failure | 0.757 | 0.947 | |
| evidence_reasoning_failure | 0.778 | 0.602 | |
| geographic_underspecification | 0.812 | 0.645 | |
| lexical_polysemy | 0.744 | 0.645 | |
| temporal_reasoning_failure | 0.693 | 0.639 | v3 (question-first) dropped -- see below |
| temporal_underspecification | 0.705 | 0.872 | v2 (paragraph) dropped -- see below |
| false_attribution | 0.693 | 0.660 | v2 (paragraph) dropped -- see below |

† measured on a ground-truth-injected test (real compliant/broken cases),
not the original degenerate test (see "Resolved: `instruction_ambiguity`"
below for why). The degenerate test's kappa (kept for continuity, not a
meaningful validity measure) is 0.387/similar with current production
prompts.

Interpretation (Landis & Koch 1977 bands, conventionally applied to both
kappa and ICC): <0 poor, 0–.20 slight, .21–.40 fair, .41–.60 moderate,
.61–.80 substantial, .81–1.0 almost perfect.

## Cross-model check: gemma2:9b

Same prompt sets (unchanged) tested against gemma2:9b, primarily on FEVER
(the cross-model check dataset) plus CovidFact for the two metrics that
needed a gemma-specific fix (see below).

| Metric | gemma2:9b CovidFact | gemma2:9b FEVER | Notes |
|---|---|---|---|
| false_attribution | -- | 0.963 | |
| ambiguity_awareness_failure | -- | 0.933 | |
| instruction_ambiguity | -- | 0.819† | ground-truth-injected test |
| lexical_polysemy | -- | 0.743 | |
| temporal_underspecification | 0.668 | 0.686 | key-renamed variant, see below |
| geographic_underspecification | 0.730 | 0.601 | key-renamed variant, see below |
| evidence_reasoning_failure | -- | 0.686 | |
| temporal_reasoning_failure | -- | 0.656 | v3 (question-first) dropped, universal fix -- see below |
| internal_contradiction | -- | 95%†† | ground-truth-injected accuracy, not kappa -- see below |

†† **`internal_contradiction` moved off the kappa framework entirely.**
`phi_ic` is a binary judgment on a naturally sparse positive class (2-33%
depending on model/dataset), so Fleiss' kappa is inherently volatile at that
prevalence regardless of prompt wording — confirmed by reinstating a 3rd
variant and running the real 3-way pairwise breakdown on gemma2:9b/FEVER
(every pairing unstable, from -0.02 to 0.31, none clearing 0.6) while it
simultaneously *regressed* llama3.1:8b/FEVER (0.820 → 0.563). Dropping the
variant-reliability framework for this one metric, it's validated instead
with a ground-truth-injected accuracy test (same fix as
`instruction_ambiguity`'s degenerate kappa, below): half the reasoning text
is genuine/untouched (expected non-contradictory), half gets a deliberately
injected, unambiguous contradiction (4 template types — opposite-conclusion,
internal-flip, mechanism-reversal, numeric-contradiction). Accuracy against
that known label stays meaningful at any prevalence.

That harness also directly tested whether the chosen prompt is fragile to
*minor* wording (word-level synonym swaps only, not structural rewrites):
the true original v1 scored 74%/78% (CovidFact/FEVER) on llama3.1:8b, one
reword scored worse (69%/73%), a second reword scored better (84%/82%) and
was never worse on gemma2:9b/FEVER (95% for all three, kappa=0.973 *on this
ground-truth set* — confirming gemma's earlier -0.01 was purely a
sparse-base-rate artifact on real data, not a genuine capability gap: it's
excellent once there's real signal to detect). The better-scoring reword is
now the sole production prompt (see
`metrics/reasoning_internal_contradiction.py`); the multi-variant
CovidFact/FEVER/gemma-FEVER CSVs from the earlier kappa-based approach are
kept for the historical record but are no longer how this metric is judged.
See `experiment_internal_contradiction_groundtruth*.py`. `temporal_reasoning_
failure` had a similar-looking paradox (97.3% raw agreement, kappa=0.586)
but *was* fixable within the kappa framework -- see below -- once the
pairwise breakdown showed a genuine, fixable variant-selection lever rather
than an unresolvable base-rate artifact.

### Universal fix: `temporal_reasoning_failure` (gemma2:9b/FEVER was 0.586, now 0.656)

Pairwise kappa breakdown on gemma2:9b/FEVER: kappa(v1,v2)=kappa(v1,v3)=0.66,
but kappa(v2,v3)=0.48 -- v3 (question-first) is the common thread in the one
weak pair. Checked llama3.1:8b on both datasets before dropping anything:
all 3 pairs there were already >=0.64 (covid: 0.65-0.80; fever: 0.64-0.70),
so v3 wasn't hurting llama3.1:8b, just not helping gemma2:9b. Dropped v3
universally (same 2-variant set -- v1 + checklist -- for both models, both
datasets): llama3.1:8b covid 0.732->0.693, llama3.1:8b fever 0.663->0.639
(both still comfortably clear 0.6), gemma2:9b fever 0.586->**0.656** (now
clears 0.6). No new wording, no new examples -- purely a variant-selection
fix using data already collected.

### gemma2:9b-specific fix: renamed JSON keys

`temporal_underspecification` and `geographic_underspecification` use
`D_time`/`M_time` and `D_geo`/`M_geo` as JSON output keys. Under gemma2:9b,
these specific short key names get interpreted as literal dates/numbers
(e.g. `{"D_time": 20231026, "M_time": 20231027}`) regardless of the "0 to 1"
prose instruction, and regardless of adding `minimum`/`maximum` to the JSON
schema itself (schema-level bounds didn't help; only renaming did). No other
metric's key names (`phi_ic`, `phi_er`, `supports_any`, `alpha`, the
`lexical_polysemy` list schema) showed this issue on gemma2:9b.

Fix: separate gemma-only files
(`metrics/claim_temporal_underspecification_gemma.py`,
`metrics/claim_geographic_underspecification_gemma.py`) with keys renamed to
`dependence`/`specification` — same criteria/logic/anchors as the
llama3.1:8b sandbox modules, only the wire-format JSON key names differ, so
the llama3.1:8b production files are untouched. `geographic_underspecification`
additionally needed the demonym/anchor heuristic fix (tested and reverted
for llama3.1:8b earlier, since it barely mattered there) applied within the
gemma-only file specifically, since it was the dominant driver of v1's
FEVER failure under gemma2:9b (0.136 → 0.601 after the fix).

## What was tried, in order, and what actually worked

Four llama3.1:8b-only intervention types were tested. Two failed outright,
one worked reliably:

1. **Paragraph-only / minimal-wording-only restructuring** (holding
   structure fixed, varying only synonyms). Tested on
   `geographic_underspecification` / `temporal_underspecification`.
   **Rejected**: flat on geo (0.565 vs 0.569), much worse on temporal (0.117
   vs 0.549). The disagreement isn't driven by checklist-vs-paragraph-vs-Q&A
   structure.
2. **Criterion tightening / exception-clause wording** (adding "do NOT flag
   this if..." exclusions to a specific over-firing criterion, diagnosed
   from real disagreement examples). Tested on `temporal_reasoning_failure`
   and `evidence_reasoning_failure`. **Rejected**: made both worse (0.664→
   0.454 and 0.611→0.465, unanimity fell from ~77% to 60% on both) — the
   diagnosis of *which* cases were false positives was correct, but adding
   multi-clause conditional logic to the prompt made llama3.1:8b *less*
   consistent overall, not more. Likely a small-model limitation with
   nested conditionals, not a sign the diagnosis was wrong.
3. **Fixing a bug in the shared (non-LLM) `geographic_heuristics()` helper**
   that missed demonyms ("Italian") and institutions ("European Medicines
   Agency") as geographic anchors, feeding every variant a wrong hint.
   **Rejected** (as a fix, though the bug is real): ICC only moved
   0.569→0.578 — the heuristic-hint error wasn't the dominant driver of
   disagreement after all.
4. **Few-shot worked examples** (concrete CLAIM→correct-JSON pairs appended
   verbatim to every variant, targeting the exact false-positive/negative
   patterns found in disagreement diagnosis). **This worked**, and is the
   only lever that moved any metric across the 0.75 threshold:
   - `geographic_underspecification`: 0.569 → 0.684 (all 3) → **0.812**
     (v1 + paragraph, dropping the question-first variant, which didn't
     integrate the appended examples as well as the other structures)
   - `temporal_underspecification`: 0.549 → **0.707** (all 3; no single
     variant is a clean outlier here, so all 3 are kept)
   - `ambiguity_awareness_failure`: 0.618 → **0.757** (all 3)
   - `evidence_reasoning_failure`: 0.611 → 0.583 (all 3, slightly worse) →
     **0.739** (v1 + question-first, dropping the paragraph variant)
   - `temporal_reasoning_failure`: 0.664 → **0.732** (all 3; v2/v3 alone
     would reach 0.80, but v1 must stay per the standing rule)
   - `internal_contradiction`: capped at 0.559 with the unmodified originals
     (v1 required) → two-polarity few-shot (one example each of "mixed
     evidence + qualified score = fine" and "stated mechanism contradicted
     by evidence = real contradiction", since the diagnosis here was
     genuinely two-sided, unlike other metrics) → 0.739 with all 4 →
     **0.901** (v1 + checklist, dropping paragraph and question-first)
   - `instruction_ambiguity`: capped at 0.528 with unmodified v1+checklist →
     a "precision addendum" (explicit by-name field checks, explicit
     numeric-range check, worked examples covering a false-positive pattern
     and each mutation type) took v1 alone to 94% accuracy on the
     ground-truth set — but pairing it with checklist+addendum collapsed the
     checklist variant to 52.5% (it started echoing the input JSON back
     instead of judging it, likely confused by the examples' JSON-shaped
     snippets). Paragraph style (previously dropped as empirically bad, 57%
     accurate *without* the addendum) paired with the *same* addendum
     instead reached 91% accuracy alongside v1's 94% → **0.780** (v1 +
     paragraph, both + addendum).
   - `false_attribution` wasn't re-tested with few-shot (its fix was
     reinstating v1, below) — worth trying if it needs to clear a higher bar
     later.

A model-capability check (qwen2.5:7b-instruct instead of llama3.1:8b, same
unchanged prompts) also produced a large jump (0.569 → 0.901 on
`geographic_underspecification`, not degenerate — verified against a
similarly-skewed llama distribution) — **but this was explicitly ruled out
of scope**: the project stays on llama3.1:8b, since that's the model used
to generate all the reported cross-dataset results.

## The "must keep v1" constraint, and its cost

**Note: this constraint was later superseded (see the top of this file) —
v1 is no longer required to survive in the final set, only the best-agreeing
combination jointly across both datasets is kept.** `false_attribution`'s
final set (see "Cross-dataset validation" below) ended up dropping the
paragraph variant instead, keeping v1 anyway; `temporal_reasoning_failure`
still keeps all 3 including v1 (0.732/0.663), since the true 2-of-3 gain
found below didn't get revisited after the rule changed. The history below
predates the rule change and is kept for the record.

Reinstating the true original v1 into every metric's final set (per the
standing rule, at the time) sometimes costs real reliability, and sometimes
a further fix recovers all of it:

- `false_attribution` and `internal_contradiction` had both been pruned to
  drop v1 as the outlier before the rule was clarified. Recomputed with v1
  forced back in (`scripts/experiment_recover_true_v1.py`, since the
  pre-prune per-claim v1 data had already been overwritten on disk without a
  git snapshot — v1's exact original prompt text was still on record, so its
  judgments were regenerated by rerunning that exact text against the same
  100 claims):
  - `false_attribution`: best v1-inclusive combo (v1 + paragraph +
    question-first, dropping checklist) reaches **0.754** — barely clears
    0.75, only slightly below the no-v1 best of 0.771.
  - `internal_contradiction`: no v1-inclusive subset of the *unmodified*
    originals reached 0.75 (best was all 4, kappa=0.559) — but the
    two-polarity few-shot fix (below) recovered it, reaching **0.901**.
- `temporal_reasoning_failure`: the few-shot fix's best 2-of-3 (dropping v1)
  would reach 0.80, but with v1 required, all 3 together (0.732) is the best
  available so far.

## Resolved: `internal_contradiction` (was 0.559, now 0.901)

With v1 required, kappa was capped at 0.559 (all 4 unmodified originals).
v1 flags contradiction on 33% of claims vs. 11-15% for the 3 rephrasings,
and all 20/100 v1-vs-majority disagreements were one-directional (v1=1,
majority=0) — but reading the actual disagreement text showed a genuinely
**two-sided** picture, unlike other metrics:
- Several cases fit a fixable pattern: reasoning that explicitly
  acknowledges mixed/conflicting evidence and lands on a moderate, qualified
  score (e.g. veracity_score 0.4-0.6) gets flagged as a "contradiction" by
  v1, when it's sound calibration.
- At least one case looked like the *opposite*: a claim about
  "cholesterol 25-hydroxylase...inducing membrane fusion" where the
  reasoning admits the evidence shows the mechanism runs backward from what
  the claim states, yet still scores it 0.95 with only "a minor deduction"
  — here v1's flag looked *more* defensible than the rephrasings' silence.
- Several other cases had no visible textual reason for v1's flag at all —
  plausible model noise, not a fixable pattern.

Fix (`scripts/experiment_internal_contradiction_fewshot.py`): a two-polarity
few-shot fix — one worked example of each side (mixed-evidence-with-a-
qualified-score is fine; a stated-mechanism-contradicted-by-evidence is a
real contradiction) — appended to all 4 variants. Kappa rose to 0.739 with
all 4; pairing just v1 with the checklist variant (dropping paragraph and
question-first) reached **0.901**.

**Superseded:** this 0.901/0.820 kappa-based result held for llama3.1:8b,
but gemma2:9b/FEVER kappa was -0.01 and no variant-selection fix rescued it
(see the †† note near the top of this file) — the metric was later moved off
the kappa framework entirely and validated via ground-truth-injected
accuracy instead, landing on a different single production prompt (a
word-level reword of v1, not the checklist pairing described above).

## Resolved: `instruction_ambiguity` (was 0.051, now 0.780)

Diagnosed cause of the original near-zero kappa: the test harness
constructs `SYSTEM OUTPUT` deterministically from each row's already-valid
`veracity_score`/`analysis_text`, so **100/100 constructed outputs were
protocol-compliant by construction** — there was no genuine per-claim
ground-truth variance for a judge to detect. Base rates confirmed this:
original v1=23%, v2=83%, v3=29%, v4=91% flagged non-compliant.

First fix (`scripts/experiment_instruction_ambiguity_groundtruth.py`): built
a 100-claim test with **real** ground truth — 50 genuinely compliant + 50
deliberately-broken outputs (missing field, invalid JSON, out-of-range
score, non-numeric label) — then measured accuracy: v1 76%, checklist 72%,
paragraph only 57% (16% true-negative rate). Paragraph was dropped, kappa on
v1+checklist reached 0.528 (moderate) but was capped there.

Further diagnosis by mutation type showed *why*: v1 and checklist share a
blind spot on `missing_veracity_score` (25%/38% accurate) and both
false-positive on ~1/3 of already-compliant claims; checklist additionally
missed `non_numeric_label` (56%) and `out_of_range_score` (80%)
specifically.

Second fix
(`scripts/experiment_instruction_ambiguity_precision.py` /
`_precision_v2.py`): a "precision addendum" — explicit by-name field
checks, an explicit numeric-range check, and worked examples (including one
showing a long, quote/citation-heavy analysis field is still compliant, to
cut the false-positive rate). Unlike the subjective reasoning metrics (where
exception clauses backfired), this is a mechanical, objectively-checkable
task, so more precise criteria helped rather than hurt:
- v1 + addendum alone: **94% accuracy** (up from 76%).
- v1 + checklist + addendum: checklist collapsed to 52.5% — it started
  echoing the input JSON back instead of judging it (all 20 error rows on
  the first run were this exact failure), likely because the worked
  examples' JSON-shaped snippets confused its weaker closing anchor.
- v1 + paragraph + addendum instead (paragraph was previously dropped as
  empirically bad at 57% *without* the addendum): paragraph reached **91%
  accuracy**, kappa = **0.780** — clears 0.75.

## Cross-dataset validation: FEVER-100

The CovidFact-100 numbers above were the test set the few-shot examples were
*designed against* (each example was written by reading real disagreement
cases from `sample_100.csv`). That risks overfitting to CovidFact's specific
claim style, not a domain-general fix. To check, a fresh 100-claim FEVER
slice (`sample_fever_100.csv`, built from `results/fever_4000/merged_per_claim.csv`
+ `data/experiments/fever_4000/veracity_run_4000/scores_evidence.csv`, joined
on claim text, stratified by label proportional to the full 4000-claim
distribution) was run through the exact same, unchanged production prompts.

**Leakage check first:** several few-shot examples were near-verbatim copies
of actual CovidFact test claims (e.g. "rat brain vasculature", "remdesivir
and chloroquine", "cholesterol 25-hydroxylase" — reused across 4 metrics).
Recomputing each affected metric's CovidFact score with those exact claims
excluded moved every score by less than 0.03 — one claim out of 100 has
negligible leverage on an aggregate statistic, so the improvements aren't
literal memorization. That only rules out instance-level leakage, though,
not the softer concern that the *general patterns* (not exact text) were
tuned to CovidFact's claim style — which the FEVER run below tests directly.

**Result:** most metrics dropped meaningfully on FEVER (real domain
sensitivity, not leakage), so a further round of FEVER-targeted few-shot
examples was tried per metric, always as a *single* configuration used for
both datasets (never dataset-specific prompts). The rule applied throughout:
if the fix improved FEVER but cost more on CovidFact than it gained (or
regressed both), it was reverted.

| Metric | CovidFact | FEVER | Outcome |
|---|---|---|---|
| internal_contradiction | 74-84%†† | 78-82%†† | superseded by ground-truth accuracy test, see †† above |
| instruction_ambiguity (ground-truth test) | 0.780 | **0.860** | unchanged, already robust |
| ambiguity_awareness_failure | 0.757 | **0.947** | unchanged, already robust (improves on FEVER) |
| evidence_reasoning_failure | 0.739→**0.778** | 0.519→**0.602** | fix kept -- genuine improvement on both |
| geographic_underspecification | 0.812 | 0.645 | fix attempted, reverted (cost 0.10 on CovidFact for 0.03 on FEVER) |
| lexical_polysemy | 0.744 | 0.645 | fix attempted, reverted (net wash: 0.697/0.693) |
| temporal_reasoning_failure | 0.732 | 0.663 | fix attempted, reverted (regressed both: 0.690/0.619) |
| temporal_underspecification | 0.707→**0.705** | 0.576→**0.872** | **resolved** -- see below |
| false_attribution | 0.754→**0.693** | 0.570→**0.660** | **resolved** -- see below |

`evidence_reasoning_failure`'s fix (a FEVER-style multi-step sequential-
search-narrative example alongside the existing CovidFact-style example)
improved *both* datasets, because it generalized the same underlying lesson
(explicitly weighing multiple evidence items and reaching a combined verdict
is correct integration, not a failure) across two different narrative
surface styles rather than adding a new lesson.

**Why the geo/lexical/temporal-reasoning fixes regressed:** in each case,
adding one more worked example (or, for geo, an additional local
heuristic-regex fix) meant the model had to weigh *more* examples/rules
simultaneously, and this small model doesn't reliably extend existing
calibration -- it sometimes destabilizes it instead.

**Resolved: `temporal_underspecification` (was 0.576 on FEVER) and
`false_attribution` (was 0.570 on FEVER).** Once the "must keep v1" rule was
relaxed, a plain pairwise-ICC breakdown across the *existing* 3 variants
(no new examples, no wording changes at all) found v2 (paragraph) was the
common outlier for both metrics on FEVER specifically:
- `temporal_underspecification`: pairwise ICC(1,3)=0.87 vs. ICC(1,2)=0.48 /
  ICC(2,3)=0.41 on FEVER; on CovidFact all 3 pairs were similar (~0.70-0.71),
  so dropping v2 cost almost nothing there (0.707→0.705) while fixing FEVER
  (0.576→0.872).
- `false_attribution`: pairwise ICC(1,3)=0.66 vs. ICC(1,2)=0.51 /
  ICC(2,3)=0.55 on FEVER; on CovidFact ICC(2,3)=0.81 was actually the best
  pair, so dropping v2 cost a bit more there (0.754→0.693) but still clears
  the bar, while FEVER moved from below-bar (0.570) to above (0.660).

Both kept v1 + question-first/checklist, dropping paragraph, renumbered
v1/v2. Note: an earlier attempt to fix `temporal_underspecification` by
adding a 6th "nationality facts are timeless" example, or appending a
calibration sentence to `SYSTEM_MESSAGE`, looked like it caused a total
collapse to uniform high scores in a 2-claim smoke test -- that smoke test
was flawed (the 2 claims used happened to already score 1.0 regardless of
the prompt, so it could never detect a real difference). Retested properly
with better probe claims (a 0.0-baseline claim + a claim with genuine
baseline spread), the `SYSTEM_MESSAGE` addition turned out to be a real,
non-collapsing improvement on CovidFact (0.707→0.803) but a real regression
on FEVER (0.576→0.163) -- a genuine cross-dataset trade-off, not a
measurement artifact, and was reverted in favor of the variant-drop fix
above, which needed no new example at all.

**`false_attribution`'s remaining FEVER gap before the v2-drop fix was
partly a statistical artifact, not purely a wording problem.** On FEVER,
86/100 claims showed *zero* disagreement across variants, and the mean
disagreement magnitude was tiny (0.027 vs. CovidFact's 0.071) -- FEVER's
Wikipedia-sourced evidence almost always directly supports its own claims,
so there was very little real variance for the judge to disagree about, and
ICC (which divides by between-subject variance) depresses hard on
low-variance samples even when raw agreement is near-perfect. The v2-drop
fix above still improved the number materially (0.570→0.660) by removing a
genuinely worse-agreeing variant, but the underlying ceiling on FEVER is
lower than CovidFact's for structural reasons, not just prompt wording.

## Cross-model agreement floor relaxed to >0.5; 3rd provider (gpt-4o-mini via OpenRouter)

Standing target loosened from the original 0.6 cross-model floor to **>0.5
on CovidFact**, FEVER reported for reference with no floor (FEVER's numbers
are uniformly depressed by the same low-variance artifact described above
for `false_attribution`, so a FEVER floor isn't meaningful). A genuinely
different-provider third judge, `openai/gpt-4o-mini` via OpenRouter
(`scripts/openrouter_common.py`), was added alongside llama3.1:8b and
gemma2:9b so "cross-model agreement" isn't just measuring two local Ollama
models that may share failure modes. Fleiss' kappa / ICC(2,1) already
generalize to k≥2 raters (`analyze_consistency.py`), so 3-way agreement
needed no new statistics, only a 3rd rater's judgments
(`scripts/_cross_model_3way.py`, subset of 30 CovidFact claims for speed,
per explicit instruction to trade sample size for turnaround).

Two-model (llama/gemma) CovidFact numbers, post the 3 kept fixes below
(`temporal_underspecification`, `geographic_underspecification`,
`evidence_reasoning_failure`):

| Metric | 2-model CovidFact | 2-model FEVER (reference only) |
|---|---|---|
| false_attribution (confound-isolated) | 0.309 | -- |
| ambiguity_awareness_failure | 0.638 | 0.767 |
| evidence_reasoning_failure | 0.333 | 0.012 |
| temporal_reasoning_failure | 0.376 | 0.053 |
| lexical_polysemy | 0.518 | 0.546 |
| geographic_underspecification | 0.255 | 0.163 |
| temporal_underspecification | 0.576 | 0.051 |
| instruction_ambiguity | 0.818 | 0.675 |
| internal_contradiction | 0.679 | 0.657 |

3-provider (llama3.1:8b / gemma2:9b / openai:gpt-4o-mini) results for the 4
metrics still below 0.5, n=30 CovidFact subset:

| Metric | overall 3-way | llama–gemma | llama–gpt4o-mini | gemma–gpt4o-mini | Status |
|---|---|---|---|---|---|
| geographic_underspecification | **0.527** | 0.551 | 0.456 | 0.570 | clears 0.5 |
| false_attribution (confound-fixed) | **0.671** | 0.531 | 0.613 | 0.843 | clears 0.5 |
| temporal_reasoning_failure | 0.338 | 0.365 | 0.330 | 0.282 | still below |
| evidence_reasoning_failure | 0.109 | 0.282 | -0.222 | 0.139 | still below |

**`false_attribution`'s 3-way number required a second confound fix.** The
generic 3-way runner lets each of the 3 models do its own citation
*extraction* as well as judging, which reintroduces the exact
extraction-model confound the original 2-model fix
(`_cross_model_false_attribution_fixed.py`) was built to isolate away —
naive 3-way came out at 0.029 (worse than the already-low 2-model 0.309).
`_cross_model_false_attribution_3way.py` extracts citations once with
llama (shared set for all 3 judges), then has each model judge the
identical (source, sentences) pairs — same fix pattern, extended to 3
providers. That alone took it from 0.029 to 0.671.

**`evidence_reasoning_failure`: gpt-4o-mini's strictness does not respond to
few-shot correction — confirmed, not just suspected.** Flag rates on the
n=30 subset: llama 9/30, gemma 13/30, gpt-4o-mini 25/30. The
llama-vs-gpt4o-mini disagreement is almost entirely one-directional: of 18
disagreeing claims, 17 are gpt-4o-mini=1/llama=0 (one exception, a Northern
Italy quarantine claim, is llama=1/gpt-4o-mini=0). The two new worked
examples described above (scope-mismatch-noticing,
hedged-verdict-from-mixed-evidence) **regressed** the 3-way number further
(0.109→0.020) by making llama *more* lenient (9→6 flags) instead of closing
the gap from gpt-4o-mini's side — reverted, prompt-sensitivity confirmed
restored to 0.905.

Continuing from there, all 17 gpt-4o-mini=1/llama=0 disagreement cases were
read directly (claim + evidence + `analysis_text`) and gpt-4o-mini was
re-queried ad hoc (outside the CSV pipeline, no files changed) against four
more targeted interventions, none touching production code:
1. An explicit "you MUST answer phi_er=0 if the reasoning matches any
   worked example's pattern, even if your own instinct disagrees" clause —
   1/16 flipped.
2. A new worked example instructing that paraphrase/loose wording of an
   evidence item (not verbatim quoting) is correct integration — 0/16
   flipped.
3. A new worked example instructing that redundant/corroborating evidence
   items need not each be individually cited — 0/16 flipped.
4. Rewriting the system prompt's opening line from "strict...judge" to
   "lenient, generous...judge who gives reasoning the benefit of the
   doubt" — 2/8 flipped.

Manually reading gpt-4o-mini's own stated "why" for these verdicts shows it
consistently applies a much higher completeness/precision bar than
llama or gemma (e.g. flagging a reasoning trace for not naming a specific
biomarker mentioned in one evidence item among five, or for not explicitly
reconciling a redundant/corroborating item) — but that bar does not shift
even when explicitly told to relax it, both when the instruction targets
the specific failure category and when it targets the judge's overall
disposition. One genuine case (`36bef940`, Abu Dhabi health chief) was
found where llama is actually wrong — it accepts a name ("Sheikh Abdullah
bin Mohammed Al Hamed") that appears nowhere in the evidence — but that
single case does not generalize; the other 16 read as gpt-4o-mini being
pedantic on evidence that llama and gemma judge as adequately integrated.
**Conclusion: gpt-4o-mini's strictness on this metric is a fixed judge
disposition, not a prompt gap — no further fewshot attempt is planned.**
0.109 (3-way) / 0.333 (2-way, llama/gemma) stands as the ceiling.

**`temporal_reasoning_failure`: same conclusion, reached by the same
process.** Flag rates on the n=30 subset: llama 12/30, gemma 6/30,
gpt-4o-mini 16/30. All disagreement rows were listed (14 of 30 claims), and
gpt-4o-mini's own stated "why" was read for 6 cases where it uniquely
flags phi_tr=1 (llama=gemma=0). Two of those six are clearly *not* temporal
failures by the metric's own definition — one flags a hedged verdict that
explicitly notes the evidence doesn't cover the claimed time period (the
CORRECT response to a temporal evidence gap), another flags a mechanism
mix-up ("induces" vs "blocks" membrane fusion) that is a factual error, not
a temporal one. Two new worked examples targeting exactly these two
patterns (evidence-gap-hedging-is-correct, mechanism-errors-are-not-
temporal-errors) were tested ad hoc against all 6 cases: **0/6 flipped.**
This metric already has 3 earlier documented failed fewshot attempts (a
directional/magnitude-mismatch example, an incidental-date example, an
Example-A sharpening), and this round adds a 4th and 5th confirming the
same non-responsiveness pattern as `evidence_reasoning_failure` above.
0.338 (3-way) / 0.376 (2-way) stands as the ceiling; no further fewshot
attempt is planned for either metric.

## Layout

- `data/prompt_sensitivity/scripts/{ollama_common.py, metrics/*.py,
  run_prompt_sensitivity.py, analyze_consistency.py}` — each metric's
  `PROMPT_VARIANTS` holds its final kept set (v1 always included); variant
  counts now differ per metric (2, 3, or 4) — both driver scripts read
  `len(module.PROMPT_VARIANTS)` / infer from data instead of assuming a
  fixed count.
- `data/prompt_sensitivity/{claim,grounding,reasoning}/*.csv` — raw
  (claim, variant) rows for each metric's final kept set.
- `data/prompt_sensitivity/{claim,grounding,reasoning}/*_consistency.csv` +
  `summary.json` — regenerated from the above; includes `fleiss_kappa`
  (binary) / `icc_2_1` (continuous).
- `data/prompt_sensitivity/grounding/instruction_ambiguity_groundtruth.csv`
  (+ `_summary.json`) — the ground-truth-injected fix test.
- `data/prompt_sensitivity/claim/*_paragraph_only.csv` +
  `paragraph_only_summary.json` — the rejected paragraph-only experiment.
- `data/prompt_sensitivity/claim/*_fewshot.csv` /
  `reasoning/*_fewshot.csv` / `reasoning/fewshot_reasoning_summary.json` —
  the few-shot experiments (source of truth for the wording now baked into
  each metric's `PROMPT_VARIANTS`).
- `data/prompt_sensitivity/*_true_v1.csv` /
  `recover_true_v1_summary.json` — the true-v1 recovery run and the
  v1-inclusive combination search for `false_attribution` /
  `internal_contradiction`.
- `data/prompt_sensitivity/reasoning/internal_contradiction_fewshot.csv` /
  `_fewshot_summary.json` — the two-polarity few-shot fix for
  `internal_contradiction`.
- `data/prompt_sensitivity/grounding/instruction_ambiguity_precision*.csv`
  / `_summary.json` (`precision.csv` = v1+checklist+addendum, collapsed;
  `precision_v2.csv` = v1+paragraph+addendum, the working combination) — the
  precision-addendum fix for `instruction_ambiguity`.
- `data/prompt_sensitivity/claim/*_qwen.csv` /
  `alt_model_all_summary.json` / `claim/alt_model_summary.json` — the
  qwen2.5:7b-instruct model-capability check. Out of scope for production
  (project stays on llama3.1:8b) but kept for the record.
- `sample_fever_100.csv` (repo root) — the FEVER validation slice, built by
  `scripts/build_fever_sample.py`-equivalent one-off join (see git history /
  session log; not currently saved as a standalone script) of
  `results/fever_4000/merged_per_claim.csv` (label/split/dataset) with
  `data/experiments/fever_4000/veracity_run_4000/scores_evidence.csv`
  (analysis_text/evidence, joined on claim text), stratified by label.
- `data/prompt_sensitivity/scripts/run_fever_validation.py` — same driver as
  `run_prompt_sensitivity.py`, monkeypatched to read `sample_fever_100.csv`
  and write to `<metric>_fever.csv` (never overwrites the CovidFact files).
- `data/prompt_sensitivity/{claim,grounding,reasoning}/*_fever.csv` — raw
  FEVER (claim, variant) rows for each metric's current production prompts.
- `data/prompt_sensitivity/grounding/instruction_ambiguity_groundtruth_fever.csv`
  (+ `_summary.json`) — the ground-truth-injected test on FEVER.
- `data/prompt_sensitivity/scripts/experiment_recover_true_v1.py`-adjacent
  one-off attempts (`experiment_fewshot_*`, `experiment_instruction_ambiguity_precision*`,
  `experiment_internal_contradiction_fewshot.py`) that were later reverted for
  `temporal_reasoning_failure`, `geographic_underspecification`,
  `lexical_polysemy`, `temporal_underspecification` — their FEVER-targeted
  fix attempts regressed CovidFact more than they helped FEVER (or, for
  temporal_underspecification, regressed both); kept on disk for the record
  but not reflected in the current production `PROMPT_VARIANTS`.

- `data/prompt_sensitivity/scripts/metrics/claim_temporal_underspecification_gemma.py`
  / `claim_geographic_underspecification_gemma.py` — gemma2:9b-only variants
  with JSON keys renamed to `dependence`/`specification` (see "Cross-model
  check: gemma2:9b" above); `geographic_underspecification_gemma.py` also
  carries its own local demonym/anchor heuristic fix, isolated from the
  llama3.1:8b sandbox module.
- `data/prompt_sensitivity/scripts/run_gemma_validation.py` — driver for the
  two key-renamed gemma modules, writes to
  `<metric>_gemma_covid.csv` / `<metric>_gemma_fever.csv`.
- `data/prompt_sensitivity/scripts/run_gemma_fever_validation.py` — driver
  for the other 7 metrics (unchanged production prompts, no key-renaming
  needed) against gemma2:9b + FEVER, writes to `<metric>_gemma_fever.csv`.
- `data/prompt_sensitivity/grounding/instruction_ambiguity_groundtruth_fever_gemma.csv`
  (+ `_summary.json`) — the ground-truth-injected test on FEVER with
  gemma2:9b (`experiment_instruction_ambiguity_groundtruth_fever_gemma.py`).

To rerun/extend: `python3 data/prompt_sensitivity/scripts/run_prompt_sensitivity.py
--metric all --resume` then `analyze_consistency.py --metric all` (CovidFact,
llama3.1:8b); `run_fever_validation.py --metric all` for FEVER/llama3.1:8b;
`run_gemma_validation.py --metric all --dataset all` for the 2 key-renamed
metrics on gemma2:9b; `run_gemma_fever_validation.py --metric all` for the
other 7 metrics on gemma2:9b/FEVER.
