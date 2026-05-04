# Pilot user study — ambiguity perception in FEVER claims

- Annotators: **13**
- Claims sampled from FEVER: **35**
- Total item-level judgments collected: **452** (out of 455 presented; 3 blank)

## Headline numbers

- **Item-level ambiguity rate** (fraction of judgments rating a claim at least *slightly ambiguous*): **61.5%** (278/452)
- **Majority-ambiguous claims** (>50% of annotators marked the claim ambiguous): **25/35 (71.4%)**
- **Supermajority-ambiguous claims** (≥2/3 of annotators): **17/35 (48.6%)**

## Distribution of overall ambiguity ratings

- Not ambiguous (clear enough to fact-check): **174** (38.5%)
- Slightly ambiguous: **159** (35.2%)
- Moderately ambiguous: **86** (19.0%)
- Highly ambiguous: **33** (7.3%)
- nan: **3** (0.7%)

## Mean Likert scores by ambiguity dimension (0=None, 1=Somewhat, 2=Strong)

- Temporal: **0.447**
- Geographic: **0.341**
- Semantic: **0.520**
- Context: **0.515**

## Ambiguity by FEVER label

| FEVER label | # claims | item-level amb. rate | majority-ambiguous claims | supermajority-ambiguous claims |
|---|---|---|---|---|
| NOT ENOUGH INFO | 14 | 58.0% | 9/14 | 5/14 |
| REFUTES | 8 | 55.9% | 5/8 | 3/8 |
| SUPPORTS | 13 | 68.6% | 11/13 | 9/13 |

## Mean dimension scores by FEVER label

| FEVER label | Temporal | Geographic | Semantic | Context |
|---|---|---|---|---|
| NOT ENOUGH INFO | 0.492 | 0.359 | 0.348 | 0.436 |
| REFUTES | 0.294 | 0.324 | 0.559 | 0.539 |
| SUPPORTS | 0.491 | 0.331 | 0.680 | 0.586 |

## Most-frequently selected ambiguity sources

- Missing time specification: **123** (27.2% of responses)
- Unclear scope / quantity / boundary: **120** (26.5% of responses)
- Vague or subjective wording: **109** (24.1% of responses)
- Unclear category or definition: **104** (23.0% of responses)
- Missing location specification: **85** (18.8% of responses)
- Multiple meanings of a word: **72** (15.9% of responses)
- Other: **17** (3.8% of responses)

## Interpretation

These results support the position that ambiguity is prevalent, structured, and perceptible in benchmark fact-checking claims, and is not reducible to evidence insufficiency: claims with definitive FEVER labels (SUPPORTS / REFUTES) were judged ambiguous at rates comparable to those labeled NOT ENOUGH INFO.
