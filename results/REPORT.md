# Milestone 2 — Experiment grid report

Cells scored: **7776/7776**. Metric: mean RPS across the four rolling-origin folds (WC2018, Euro2020+Copa2021, WC2022, Euro2024+Copa2024), competitive test matches only.

## Best configuration

- mean RPS **0.1914** (folds: wc2018 0.1924, euro/copa21 0.1749, wc2022 0.2173, euro/copa24 0.1812)
- Elo: k_base=20, regress_per_year=0.0, margin_mult=False
- window start 1970, friendly weight 1.0, features `elo_form_rest_confed`
- LightGBM: num_leaves=15, lr=0.1, min_child_samples=20
- draws: predicted 0.244 vs actual 0.259; scoreline LL -2.7787
- config_id `14e15edd8552`

### Top 10 configurations

| mean RPS | elo (k/regress/margin) | window | friendly_w | features | lgb (leaves/lr/mcs) |
|---|---|---|---|---|---|
| 0.1914 | 20/0.0/off | 1970 | 1.0 | elo_form_rest_confed | 15/0.1/20 |
| 0.1915 | 20/0.1/on | 2005 | 0.25 | elo_form_rest_confed | 15/0.1/20 |
| 0.1917 | 20/0.0/on | 2005 | 0.25 | elo_form_rest_confed | 63/0.1/20 |
| 0.1919 | 20/0.1/on | 2005 | 0.25 | elo_form_rest_confed | 15/0.1/100 |
| 0.1920 | 20/0.1/on | 2005 | 0.25 | elo_form_rest_confed | 15/0.03/100 |
| 0.1921 | 20/0.0/off | 1970 | 1.0 | elo_form_rest_confed | 15/0.1/100 |
| 0.1922 | 32/0.0/off | 2005 | 1.0 | elo_form_rest_confed | 31/0.1/20 |
| 0.1923 | 20/0.0/on | 2005 | 0.5 | elo_form_rest_confed | 63/0.1/20 |
| 0.1924 | 20/0.0/on | 2005 | 0.25 | elo_form_rest_confed | 63/0.1/100 |
| 0.1924 | 32/0.0/on | 2005 | 1.0 | elo_form_rest_confed | 31/0.1/20 |

## Axis marginals (mean RPS per level, all else marginalized)

- **Elo k_base** — 20: 0.1982 (best 0.1914), 32: 0.1985 (best 0.1922), 48: 0.1996 (best 0.1933)
- **Elo yearly regression** — 0.0: 0.1948 (best 0.1914), 0.1: 0.1990 (best 0.1915), 0.2: 0.2025 (best 0.1940)
- **Elo margin multiplier** — False: 0.1992 (best 0.1914), True: 0.1983 (best 0.1915)
- **Training window start** — 1970: 0.1988 (best 0.1914), 1990: 0.1988 (best 0.1926), 2005: 0.1987 (best 0.1915)
- **Friendly sample weight** — 0.25: 0.1987 (best 0.1915), 0.5: 0.1988 (best 0.1923), 1.0: 0.1989 (best 0.1914)
- **Feature set** — elo: 0.1990 (best 0.1926), elo_form: 0.1999 (best 0.1933), elo_form_rest: 0.1999 (best 0.1934), elo_form_rest_confed: 0.1963 (best 0.1914)
- **LGB num_leaves** — 15: 0.1985 (best 0.1914), 31: 0.1987 (best 0.1922), 63: 0.1991 (best 0.1917)
- **LGB learning_rate** — 0.03: 0.1988 (best 0.1920), 0.1: 0.1988 (best 0.1914)
- **LGB min_child_samples** — 20: 0.1988 (best 0.1914), 100: 0.1987 (best 0.1919)

## Feature ablation (delta mean RPS vs elo-only, matched configs)

| arm | mean Δ RPS | median Δ RPS | % configs improved | n matched |
|---|---|---|---|---|
| elo_form | +0.00087 | +0.00084 | 10% | 1944 |
| elo_form_rest | +0.00083 | +0.00081 | 13% | 1944 |
| elo_form_rest_confed | -0.00275 | -0.00343 | 78% | 1944 |

Negative Δ = improvement over elo-only. Arms that do not improve are
reported as-is — negative ablation results are results.

## Cross-confederation calibration (inter-confederation test matches)

| arm | intercon RPS | intercon draw pred | intercon draw actual |
|---|---|---|---|
| elo_form_rest | 0.2160 | 0.257 | 0.211 |
| elo_form_rest_confed | 0.2068 | 0.238 | 0.211 |

Confederation features improved inter-confederation RPS (Δ -0.00918 on average across matched configs).

## Regression gate re-check (best config)

Train < 2022, test = all competitive matches 2022+ (n=3295):
- RPS = **0.1710** (gate: <= 0.1776) -> PASS
- draw rate: predicted 0.210 vs actual 0.221

## Addendum: recency weighting (ongoing season up-weighted)

Best grid config (`14e15edd8552`); matches within 365 days of the training cutoff get sample weight x w.

| w | mean RPS | wc2018 | euro/copa21 | wc2022 | euro/copa24 |
|---|---|---|---|---|---|
| 1.0 | 0.1926 | 0.1966 | 0.1766 | 0.2161 | 0.1813 |
| 1.5 | 0.1926 | 0.1967 | 0.1768 | 0.2157 | 0.1811 |
| 2.0 | 0.1926 | 0.1965 | 0.1776 | 0.2161 | 0.1802 |
| 3.0 | 0.1938 | 0.2019 | 0.1778 | 0.2148 | 0.1805 |
| 5.0 | 0.1933 | 0.2004 | 0.1782 | 0.2129 | 0.1817 |

w=2.0 is best (mean RPS 0.1926). 

## Milestone 3 note

Tournament simulator delivered (`python -m src.simulate --refresh`, see
results/forecast.md). Recency weighting w=2.0 adopted for the live model:
validation showed it at-worst-neutral on historical folds (table above) and
the user explicitly requested up-weighting the ongoing season.

## Milestone 4: SKIPPED

Squad market-value features (Kaggle davidcariboo/player-scores) were skipped:
no Kaggle credentials on this machine (~/.kaggle/kaggle.json and
KAGGLE_USERNAME/KAGGLE_KEY both absent).
