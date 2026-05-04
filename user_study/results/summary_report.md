# Pilot user study — ambiguity perception in FEVER claims

- Annotators: **13**
- Claims sampled from FEVER: **35**
- Total item-level judgments: **455**

## Headline numbers

- **Item-level ambiguity rate** (fraction of judgments rating a claim at least *slightly ambiguous*): **61.1%** (278/455)
- **Majority-ambiguous claims** (>50% of annotators marked the claim ambiguous): **25/35 (71.4%)**
- **Supermajority-ambiguous claims** (≥2/3 of annotators): **16/35 (45.7%)**

## Distribution of overall ambiguity ratings

- Not ambiguous (clear enough to fact-check): **174** (38.2%)
- Slightly ambiguous: **159** (34.9%)
- Moderately ambiguous: **86** (18.9%)
- Highly ambiguous: **33** (7.3%)
- nan: **3** (0.7%)

## Mean Likert scores by ambiguity dimension (0=None, 1=Somewhat, 2=Strong)

- Temporal: **0.444**
- Geographic: **0.338**
- Semantic: **0.521**
- Context: **0.514**

## Ambiguity by FEVER label

| FEVER label | # claims | item-level amb. rate | majority-ambiguous claims | supermajority-ambiguous claims |
|---|---|---|---|---|
| NOT ENOUGH INFO | 14 | 57.7% | 9/14 | 5/14 |
| REFUTES | 8 | 54.8% | 5/8 | 2/8 |
| SUPPORTS | 13 | 68.6% | 11/13 | 9/13 |

## Mean dimension scores by FEVER label

| FEVER label | Temporal | Geographic | Semantic | Context |
|---|---|---|---|---|
| NOT ENOUGH INFO | 0.489 | 0.357 | 0.357 | 0.440 |
| REFUTES | 0.288 | 0.317 | 0.548 | 0.529 |
| SUPPORTS | 0.491 | 0.331 | 0.680 | 0.586 |

## Most-frequently selected ambiguity sources

- Missing time specification: **123** (27.0% of responses)
- Unclear scope / quantity / boundary: **120** (26.4% of responses)
- Vague or subjective wording: **109** (24.0% of responses)
- Unclear category or definition: **105** (23.1% of responses)
- Missing location specification: **85** (18.7% of responses)
- Multiple meanings of a word: **73** (16.0% of responses)
- Other: **17** (3.7% of responses)

## Interpretation

These results support the position that ambiguity is prevalent, structured, and perceptible in benchmark fact-checking claims, and is not reducible to evidence insufficiency: claims with definitive FEVER labels (SUPPORTS / REFUTES) were judged ambiguous at rates comparable to those labeled NOT ENOUGH INFO.
