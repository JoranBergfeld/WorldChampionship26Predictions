# Milestone 1 — Poisson + Dixon-Coles vs logistic baseline

Model: shared symmetric LightGBM Poisson (default params, friendly weight 0.5,
train window start 1970), DC rho fit on last 4,000 competitive train matches per fold.

| fold | n | rho | RPS model | RPS baseline | logloss model | logloss baseline | scoreline LL | draw pred | draw actual |
|---|---|---|---|---|---|---|---|---|---|
| wc2018 | 64 | -0.018 | 0.2044 | 0.2079 | 0.9657 | 0.9737 | -2.8030 | 0.253 | 0.203 |
| euro_copa_2021 | 79 | -0.029 | 0.1754 | 0.1742 | 0.9244 | 0.9180 | -2.7480 | 0.235 | 0.266 |
| wc2022 | 64 | -0.035 | 0.2180 | 0.2205 | 1.0463 | 1.0558 | -3.0021 | 0.253 | 0.234 |
| euro_copa_2024 | 83 | -0.026 | 0.1769 | 0.1805 | 0.9558 | 0.9710 | -2.5677 | 0.244 | 0.313 |

Mean RPS across folds: model **0.1937**, baseline **0.1958**.

## Regression gate (train < 2022, test = all competitive matches 2022+)

- n = 3295, rho = -0.037
- Model RPS = **0.1700** (gate: <= 0.1776) -> PASS
- Baseline RPS = 0.1709 (quoted reference: 0.1776)
- Draw rate: predicted 0.207 vs actual 0.221 (gate: nonzero, roughly calibrated vs ~0.22)

Note: the tournament folds are a harder evaluation (balanced opponents,
neutral venues), hence higher RPS than the all-competitive gate holdout.
