# World Cup 2026 Match & Scoreline Predictor

Predicts international football match outcomes and scorelines, and simulates
the 2026 World Cup. Two gradient-boosted regression heads (one shared
symmetric LightGBM Poisson model) predict expected goals per side; a
Dixon-Coles-adjusted Poisson grid over 0–10 goals derives scoreline
probabilities, W/D/L probabilities, and feeds a Monte Carlo bracket
simulator.

> **Provenance note:** this repository was rebuilt from scratch on
> 2026-06-11. The original data foundation (Elo engine, feature table,
> logistic baseline) referenced by the project spec was absent, so it was
> reconstructed from the spec's own description. The regression gate
> (RPS <= 0.1776 on the competitive 2022+ holdout) is reproduced by the
> reconstructed logistic baseline (0.1709 on that holdout).

## Data

`data/results.csv` and `data/shootouts.csv` come from
[martj42/international_results](https://github.com/martj42/international_results)
(~49k internationals since 1872, updated during tournaments). Rows with
missing scores are unplayed fixtures (e.g. WC 2026). Friendlies are
identified by `tournament == "Friendly"`; everything else counts as
competitive. Re-download with `python -c "from src.data import refresh; refresh()"`.

## Modules

| module | responsibility |
|---|---|
| `src/data.py` | load/refresh dataset; played-match vs fixture split |
| `src/elo.py` | sequential Elo engine; **all hyperparameters are constructor args**; returns pre-match ratings |
| `src/features.py` | leak-free long-format feature table (two rows per match: team/opponent perspective, `is_home` flag) |
| `src/folds.py` | rolling-origin folds (WC18, Euro20+Copa21, WC22, Euro24+Copa24) |
| `src/metrics.py` | RPS (primary, ordered H/D/A), log loss, scoreline log-likelihood, calibration |
| `src/baseline.py` | scipy multinomial logistic baseline on Elo diff + venue |
| `src/dixon_coles.py` | DC tau, rho MLE, 0–10 score grid, derived probabilities |
| `src/model.py` | shared symmetric LightGBM Poisson goals model |
| `src/evaluate.py` | fold-by-fold evaluation vs baseline + regression gate |

## Leak-free conventions (do not break)

- Every feature for match *m* is computable strictly pre-kickoff: it uses
  only matches dated before *m*. Rolling form is `shift(1)`-then-roll; a
  match never feeds its own features.
- Elo ratings attached to a match are **pre-match** ratings.
- When tuning Elo hyperparameters, ratings are recomputed per config —
  never reused from an incompatible global pass.
- `tests/test_features.py::test_no_temporal_leakage` enforces this: it
  flips a future result and asserts all earlier feature rows (and the
  flipped match's own rows) are unchanged. Keep it green.
- Test sets contain competitive matches only; friendlies may appear in
  training (down-weighted, weight is a grid axis).

## Elo inflation note (confederation features)

Elo points are conserved within any closed pool of teams. Confederations
play mostly internally, so rating scales drift apart across
confederations; cross-confederation fixtures (common at World Cups) are
exactly where raw Elo differences are least trustworthy. Milestone 2 adds
confederation features, including the pairwise confederation matchup
category, to let the model correct for this — calibration is checked
separately on inter-confederation matches.

## How to run

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt
# macOS: LightGBM needs OpenMP -> brew install libomp

.venv/bin/python -m pytest            # all tests incl. the leakage test
.venv/bin/python -m src.evaluate      # fold metrics + gate -> results/milestone1.md
.venv/bin/python -m src.experiments   # resumable grid -> results/grid.csv
.venv/bin/python -m src.experiments --report   # -> results/REPORT.md
```

## Matchday refresh (run after every matchday)

```bash
.venv/bin/python -m src.simulate --refresh
```

This re-downloads the dataset (played World Cup matches gain scores),
retrains the best grid config on everything through yesterday (matches
from the last 365 days weighted x2 — see the REPORT.md addendum),
re-predicts only the still-unplayed fixtures, re-runs 10,000 Monte Carlo
tournaments (played matches enter as fixed results), and regenerates
`results/forecast.md`. Idempotent: a fixed seed and full-file rewrite
mean re-running without new data reproduces the same forecast.
Modeling approximations are documented in the `src/simulate.py`
docstring.

## Evaluation

Rolling-origin by tournament; competitive matches only in test sets. RPS
(three-way ordered) is the primary metric and the only one optimized;
accuracy is reported but never optimized. Regression gate: RPS <= 0.1776
and a nonzero, roughly calibrated draw rate (actual ~22%) on the
all-competitive 2022+ holdout (train < 2022).

Current results: see `results/milestone1.md`.
