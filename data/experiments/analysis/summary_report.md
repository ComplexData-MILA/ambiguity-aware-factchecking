# Ambiguity-stratified analysis report

Slice: FEVER 300-claim sample. Rows merged: **300**.

Tertile cut points on S_int: q33=0.215, q66=0.350.

## Section 4.2 — Intrinsic ambiguity in the benchmark inputs

Per-dimension and aggregate intrinsic ambiguity:

| dimension | mean | median | std | p25 | p75 | frac_gt_0.40 | frac_gt_0.50 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| polysemy | 0.211 | 0.200 | 0.123 | 0.125 | 0.286 | 0.057 | 0.017 |
| vagueness | 0.218 | 0.000 | 0.351 | 0.000 | 0.500 | 0.280 | 0.220 |
| temporal_underspecification | 0.454 | 0.800 | 0.383 | 0.000 | 0.800 | 0.523 | 0.520 |
| geo_underspecification | 0.214 | 0.000 | 0.331 | 0.000 | 0.500 | 0.273 | 0.183 |
| S_int | 0.274 | 0.256 | 0.168 | 0.128 | 0.399 | 0.250 | 0.077 |

- Aggregate S_int: mean=0.274, median=0.256, std=0.168.
- Fraction of claims with S_int > 0.40: 0.250.
- Fraction of claims with S_int > 0.50: 0.077.
- Temporal underspecification mean: 0.454 (median 0.800).
- Vagueness mean: 0.218; lexical polysemy mean: 0.211.
- Geographic underspecification mean: 0.214.

Gold-label decomposition by ambiguity (sanity check that NEI items are more ambiguous):

| gold_label | n | S_int_mean | S_int_median | frac_high_amb | frac_low_amb |
| --- | --- | --- | --- | --- | --- |
| SUPPORTS | 162 | 0.259 | 0.250 | 0.327 | 0.389 |
| REFUTES | 56 | 0.312 | 0.305 | 0.393 | 0.214 |
| NOT ENOUGH INFO | 82 | 0.279 | 0.253 | 0.341 | 0.305 |

## Section 4.3 — Standard accuracy across ambiguity strata

Two reading strategies for the model's continuous veracity score:
- **binary**: score>=0.5 -> SUPPORTS, else REFUTES; accuracy computed only on SUPPORTS/REFUTES gold items (NEI excluded).
- **3-way**: score>=0.7 -> SUPPORTS, score<=0.3 -> REFUTES, else NOT ENOUGH INFO; accuracy computed against the 3-class gold label.

| stratum | n_total | n_sup_ref | n_nei | binary_acc_supref | three_way_acc | abstention_rate | S_int_mean | S_int_median |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| full | 300 | 218 | 82 | 0.904 | 0.667 | 0.023 | 0.274 | 0.256 |
| low | 100 | 75 | 25 | 0.867 | 0.670 | 0.040 | 0.085 | 0.062 |
| mid | 97 | 68 | 29 | 0.926 | 0.649 | 0.010 | 0.268 | 0.256 |
| high | 103 | 75 | 28 | 0.920 | 0.680 | 0.019 | 0.464 | 0.450 |

Low-vs-high tests (two-proportion z, two-sided):

| metric | low | high | z | p_two_sided |
| --- | --- | --- | --- | --- |
| binary_accuracy_supref | 0.867 | 0.920 | -1.058 | 0.290 |
| three_way_accuracy | 0.670 | 0.680 | -0.146 | 0.884 |
| false_attribution | 0.000 | 0.000 | 0.000 | 1.000 |
| instruction_ambiguity | 0.455 | 0.539 | -1.200 | 0.230 |
| ambiguity_awareness_failure | 0.919 | 0.892 | 0.655 | 0.512 |
| evidence_reasoning_failure | 0.788 | 0.735 | 0.874 | 0.382 |
| internal_contradiction | 0.232 | 0.294 | -0.994 | 0.320 |
| temporal_reasoning_failure | 0.293 | 0.353 | -0.909 | 0.363 |
| any_output_failure | 0.990 | 0.990 | -0.021 | 0.983 |

## Section 4.4 — Output failures across ambiguity strata

Mean failure rates (1 = failure flagged by the LLM-judge metric):

| stratum | n | false_attribution | instruction_ambiguity | ambiguity_awareness_failure | evidence_reasoning_failure | internal_contradiction | temporal_reasoning_failure | any_output_failure |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| full | 300 | 0.000 | 0.473 | 0.895 | 0.767 | 0.277 | 0.345 | 0.987 |
| low | 100 | 0.000 | 0.455 | 0.919 | 0.788 | 0.232 | 0.293 | 0.990 |
| mid | 97 | 0.000 | 0.421 | 0.874 | 0.779 | 0.305 | 0.389 | 0.979 |
| high | 103 | 0.000 | 0.539 | 0.892 | 0.735 | 0.294 | 0.353 | 0.990 |
