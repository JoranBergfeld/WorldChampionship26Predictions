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

## Forecast insights (opening day, 2026-06-11)

Snapshot generated before the first match; regenerated views live in
`results/forecast.md` after every `--refresh`. 10,000 Monte Carlo runs,
best grid config `14e15edd8552`, ongoing season weighted x2.

### Champion probabilities (top 10)

| # | team | champion | reaches final |
|---|---|---|---|
| 1 | Argentina | **18.3%** | 28.0% |
| 2 | Spain | **15.7%** | 24.9% |
| 3 | France | **10.6%** | 19.1% |
| 4 | Brazil | **9.1%** | 16.9% |
| 5 | England | **6.6%** | 12.4% |
| 6 | Portugal | **6.5%** | 12.7% |
| 7 | Colombia | **4.5%** | 9.7% |
| 8 | Netherlands | **4.2%** | 9.1% |
| 9 | Germany | **3.7%** | 8.4% |
| 10 | Ecuador | **3.3%** | 7.8% |

Most likely final: Argentina vs Spain (6.1%), then Argentina-France
(3.6%) and Brazil-Spain (2.5%).

### Match insights

- The model makes the **USA an underdog in two of three home group
  games** (Paraguay 42-30, Turkey 53-23) while backing the other hosts:
  Mexico win Group A in 76% of runs, Canada open at 62% vs Bosnia.
- Biggest favourites: Argentina 94% (vs Jordan), Germany 94% (vs
  Curaçao), Spain 92% (vs Saudi Arabia), Belgium 87% (vs New Zealand).
- True coin flips: South Korea-Czech Republic, Ecuador-Germany,
  Egypt-Iran, Cape Verde-Saudi Arabia, Algeria-Austria,
  Colombia-Portugal.
- The confederation matchup features (the Milestone 2 winner) visibly
  reprice cross-confederation games: South Korea's +102 Elo edge over
  the Czechs becomes a 36/28/36 coin flip; CAF sides get systematic
  credit raw Elo denies them (Brazil only 54% vs Morocco).
- Mexico's host paradox: highest group-win rate in the field (76%) but
  only 23% to reach the quarters — home advantage ends where the
  knockout bracket begins.

Per-fixture predictions (most likely score + W/D/L for all 72 group
games, by matchday): `results/forecast.md`.

### Derived golden boot (top 6) — read the caveats

The model is team-level; this is expected team tournament goals x the
player's share of his national team's goals since June 2024
(`python -m src.scorers`). No squad/injury/role awareness.

| # | player | team | expected goals |
|---|---|---|---|
| 1 | Enner Valencia | Ecuador | 4.1 |
| 2 | Lautaro Martínez | Argentina | 3.7 |
| 3 | Harry Kane | England | 3.3 |
| 4 | Cristiano Ronaldo | Portugal | 3.0 |
| 5 | César Montes | Mexico | 2.8 |
| 6 | Raúl Jiménez | Mexico | 2.8 |

Caveats: the Mexico entries are small-sample artifacts (3 goals each in
a 10-goal team window — Montes is a centre-back); Valencia's #1 rests on
Ecuador being this model's quiet favourite plus a 46% historical share
at age 36. The robust names (big share x big team volume) are Lautaro,
Kane, Ronaldo, Mbappé (2.5), Oyarzabal (2.4). Haaland caps at 2.3
because Norway exits in the group 60%+ of the time. Real squad data
(skipped Milestone 4) would fix the artifacts.

## Evaluation

Rolling-origin by tournament; competitive matches only in test sets. RPS
(three-way ordered) is the primary metric and the only one optimized;
accuracy is reported but never optimized. Regression gate: RPS <= 0.1776
and a nonzero, roughly calibrated draw rate (actual ~22%) on the
all-competitive 2022+ holdout (train < 2022).

Current results: see `results/milestone1.md`.
