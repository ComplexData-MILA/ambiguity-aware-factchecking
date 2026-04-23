# Ambiguity summary report

- **Source:** `C:/Users/dorsa/Desktop/ambiguity-aware-factchecking/data/fever_claims_slice_300_claim_ambiguity.csv`
- **Generated (UTC):** 2026-04-19 22:43:51
- **Rows:** 300

## Overall ambiguity

**Composite score** is the mean of the four metrics (each on \[0,1\]); **composite %** is that mean × 100 (so 100% would mean every metric at 1.0 on average).

- **Composite ambiguity:** **27.41%** (mean of polysemy, vagueness, temporal, geo)

| Dimension | Mean (0–1) |
|-----------|------------|
| Polysemy (lexical) | 0.2115 |
| Vagueness | 0.2177 |
| Temporal underspecification | 0.4537 |
| Geographic underspecification | 0.2137 |

### Most problematic dimension (by mean score)

1. **Temporal underspecification** — mean 0.4537
2. **Vagueness** — mean 0.2177
3. **Geographic underspecification** — mean 0.2137
4. **Polysemy (lexical)** — mean 0.2115

### How often each dimension is highest on a claim

For each claim, the metric with the largest value wins; ties split credit equally (so tied metrics each get 0.5 when two tie, etc.). Credits sum to **300** (= number of claims with valid scores).

| Dimension | Win credits | % of claims |
|-------------|-------------|-------------|
| Temporal underspecification | 125.50 | 41.8% |
| Polysemy (lexical) | 69.50 | 23.2% |
| Vagueness | 53.50 | 17.8% |
| Geographic underspecification | 51.50 | 17.2% |

## By veracity label

| Veracity | Count | Composite % | Mean polysemy | Mean vagueness | Mean temporal | Mean geo |
|----------|-------|---------------|---------------|----------------|---------------|----------|
| `false` | 56 | 31.17 | 0.1951 | 0.2893 | 0.4786 | 0.2839 |
| `true` | 162 | 25.86 | 0.2180 | 0.1931 | 0.4475 | 0.1759 |
| `unknown` | 82 | 27.90 | 0.2098 | 0.2173 | 0.4488 | 0.2402 |

### Strongest dimension per veracity (by mean)

- **`false`** (56 claims): highest mean is **Temporal underspecification** (0.4786).
- **`true`** (162 claims): highest mean is **Temporal underspecification** (0.4475).
- **`unknown`** (82 claims): highest mean is **Temporal underspecification** (0.4488).

## Optional: dispersion

- Polysemy score stdev (all rows): **0.1234**

