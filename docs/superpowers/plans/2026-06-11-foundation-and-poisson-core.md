# WC2026 Predictor — Foundation + Poisson Model Core Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Rebuild the (missing) data foundation, then deliver Milestone 1: a symmetric LightGBM Poisson goals model with a Dixon-Coles-adjusted score grid, evaluated fold-by-fold against a logistic baseline.

**Architecture:** One shared LightGBM `objective='poisson'` regressor trained on team/opponent long-format rows (two rows per match, `is_home` feature) predicts λ for each side. An independent Poisson grid over 0–10 goals gets a Dixon-Coles ρ adjustment on the {0,1}×{0,1} cells (ρ fit by MLE on the most recent 4,000 competitive train matches per fold). The grid yields scoreline probabilities, P(H/D/A), most-likely score, and O/U 2.5. Rolling-origin validation by tournament; RPS primary.

**Tech Stack:** Python 3.12, LightGBM, pandas, numpy, scipy, pytest. No sklearn (not in the allowed stack — baseline logistic is fit with scipy.optimize). uv-managed venv. No notebooks.

**Context discovered before planning (IMPORTANT):** The spec says to build on an existing foundation (README.md, src/elo.py, src/features.py, data/, logistic baseline with RPS 0.1776). **None of it exists** — the project directory was empty and no matching repo exists locally or on the user's GitHub. This plan therefore includes Milestone 0 to reconstruct that foundation from the spec's own description. The regression gate stays as given: RPS ≤ 0.1776 on competitive 2022+ holdout, with a roughly calibrated draw rate (~22% actual).

**Leak-free conventions (apply to every task):**
- Every feature for match *m* uses only matches with `date < m.date`. Rolling stats are shift(1)-style: the match itself is never included in its own features.
- Elo pre-match ratings are taken *before* applying the match result. Elo is recomputed per Elo-config (and per fold usage is naturally causal since ratings at match *m* depend only on earlier matches).
- Test sets: competitive matches only. Friendlies allowed in training.
- The leakage test (Task 5) flips a future result and asserts feature rows of earlier matches are byte-identical.

**Fold definitions (module `src/folds.py`):**

| fold | train cutoff (exclusive) | test set (competitive only) |
|---|---|---|
| wc2018 | 2018-06-14 | FIFA World Cup 2018 matches |
| euro_copa_2021 | 2021-06-01 | UEFA Euro 2020 + Copa América 2021 matches |
| wc2022 | 2022-11-01 | FIFA World Cup 2022 matches |
| euro_copa_2024 | 2024-06-01 | UEFA Euro 2024 + Copa América 2024 matches |

(The spec's "train <2018 / <2021 / <2022-11 / <2024-06" mapped to the day each test tournament window opens; test matches are identified by `tournament` name + year of date.)

---

## File Structure

```
requirements.txt          pinned deps
README.md                 data foundation + how to run
data/results.csv          martj42/international_results (downloaded, gitignored? NO — committed for reproducibility)
data/shootouts.csv        same source (needed Milestone 3)
src/__init__.py
src/data.py               load/download results; competitive flag; tournament tagging
src/elo.py                Elo engine, all hyperparams constructor args
src/features.py           long-format leak-free feature table builder
src/folds.py              rolling-origin fold definitions
src/metrics.py            RPS, multiclass log loss, scoreline LL, calibration table
src/baseline.py           scipy multinomial logistic baseline (elo_diff + home)
src/dixon_coles.py        tau, rho MLE fit, score grid + derived probabilities
src/model.py              symmetric LightGBM Poisson goals model
src/evaluate.py           CLI: fold-by-fold eval, model vs baseline → results/milestone1.md
tests/test_elo.py
tests/test_features.py    includes THE leakage test
tests/test_dixon_coles.py
tests/test_model.py
results/milestone1.md     checkpoint report (generated)
```

---

### Task 0: Scaffolding

**Files:** Create `requirements.txt`, `.gitignore`, `src/__init__.py`, `tests/__init__.py`

- [ ] git init; create venv with `uv venv --python 3.12 .venv`
- [ ] `requirements.txt`: lightgbm, pandas, numpy, scipy, pytest, requests — pin exact versions uv resolves
- [ ] install, verify `python -c "import lightgbm"` works; commit

### Task 1: Data module (`src/data.py`)

- [ ] Download `results.csv` + `shootouts.csv` from `https://raw.githubusercontent.com/martj42/international_results/master/` into `data/`
- [ ] `load_results(path) -> DataFrame`: parse `date` to datetime, sort by date (stable), add `match_id` (row index after sort), `is_friendly = tournament == "Friendly"`, drop rows with NaN scores (unplayed fixtures kept separately via `load_fixtures` for Milestone 3)
- [ ] Test: dates monotonically nondecreasing, no NaN scores, friendly flag correct; commit

### Task 2: Elo engine (`src/elo.py`)

All hyperparameters constructor args:

```python
class Elo:
    def __init__(self, k_base=32.0, home_adv=80.0, margin_mult=True,
                 regress_per_year=0.0, initial=1500.0, friendly_k_factor=0.5):
```

- [ ] `run(df) -> DataFrame(match_id, elo_home, elo_away)` — pre-match ratings. Sequential over date-sorted matches:
  - expected home score `E = 1/(1+10**-((Rh + home_adv*(not neutral) - Ra)/400))`
  - actual `S` ∈ {1, 0.5, 0}; margin multiplier (eloratings.net): 1 if gd≤1, 1.5 if gd==2, (11+gd)/8 if gd≥3 (only when `margin_mult`)
  - K = k_base × margin × (friendly_k_factor if friendly else 1)
  - `regress_per_year`: at each new calendar year boundary, ratings shrink toward initial by that fraction
- [ ] Tests: symmetric zero-sum updates (without regression), winner gains, pre-match property (rating row for match m unaffected by m's own result), home_adv ignored when neutral
- [ ] Commit

### Task 3: Feature table (`src/features.py`)

`build_features(results, elo_cfg) -> DataFrame` — **long format**, two rows per match (perspective = team, opponent):

Columns: `match_id, date, team, opponent, is_home (1 only for non-neutral home side), neutral, is_friendly, team_elo, opp_elo, elo_diff, team_form_pts5, opp_form_pts5, team_gs5, team_gc5, opp_gs5, opp_gc5, team_rest_days, opp_rest_days, goals (target = goals scored by team)`

- form: rolling mean over team's previous 5 matches (any type) of points (3/1/0), goals scored, conceded — excluding current match; NaN for first appearances (LightGBM handles NaN natively; baseline uses only elo)
- rest_days: days since team's previous match, clipped to 60; NaN first match
- [ ] Implementation via a single chronological pass or per-team shifted groupby — every stat from strictly earlier matches
- [ ] **THE leakage test** (`tests/test_features.py::test_no_temporal_leakage`): build features; pick a 2023 match, flip its result (swap scores, make it 9–0); rebuild; assert all feature rows for matches with `date <= altered_match.date` are exactly equal (including the altered match's own feature rows — pre-kickoff features can't see its result)
- [ ] Test: is_home semantics, form excludes current match (hand-computed mini-fixture)
- [ ] Commit

### Task 4: Metrics (`src/metrics.py`)

- [ ] `rps(probs_hda, outcome)` — ordered A<D<H, mean over matches: `mean(sum((cumsum(p) - cumsum(o))**2) / 2)` with vectors ordered [H, D, A] (order consistent everywhere; document it)
- [ ] `log_loss_multiclass`, `scoreline_log_likelihood(grids, scores)` (mean log P(observed score), clip goals at 10), `calibration_table(probs, outcomes, bins)`
- [ ] Tests: RPS of perfect forecast = 0, uniform forecast on known case matches hand value (e.g. [1/3,1/3,1/3] vs home win → ((1/3-1)²+(2/3-1)²)/2 = 0.2778/… compute exactly), commit

### Task 5: Logistic baseline (`src/baseline.py`)

- [ ] 3-class softmax regression fit with `scipy.optimize.minimize` (L-BFGS), features: `[elo_diff + home_adv_effect, neutral]` per match (match-level, not long format); predicts P(H/D/A)
- [ ] Test: on synthetic data with known separation it orders probabilities correctly; commit

### Task 6: Dixon-Coles (`src/dixon_coles.py`)

```python
def tau(x, y, lh, la, rho): ...           # DC adjustment factor for cells x,y in {0,1}
def fit_rho(lh, la, gh, ga) -> float      # MLE via minimize_scalar, bounds (-0.9, 0.9)
def score_grid(lh, la, rho, max_goals=10) -> (11,11) ndarray  # renormalized
def grid_outcomes(grid) -> dict(p_home, p_draw, p_away, top_score, p_over25)
```

- [ ] Tests: grid sums to 1; rho=0 grid == plain Poisson product; DC marginal distortion small (sum of |marginal change| < 0.02 for typical λ, ρ=-0.1); fit_rho recovers sign on synthetic DC-sampled data
- [ ] Commit

### Task 7: Goals model (`src/model.py`)

```python
class GoalsModel:
    FEATURES = [is_home, neutral, is_friendly?NO — train-only context... include is_friendly? test sets are competitive; include it so model learns friendly scoring inflation, fixtures predicted with 0]
    def fit(long_df, sample_weight=None, lgb_params=None)   # objective='poisson'
    def predict_lambdas(match_level_features) -> (lam_home, lam_away)
```

- Default lgb_params: num_leaves=31, learning_rate=0.05, n_estimators=400, min_child_samples=50 (tuned later in Milestone 2 grid)
- Friendly down-weighting via `sample_weight` (default 0.5 for friendlies in M1 — a grid axis later)
- [ ] Test: λ monotone nondecreasing in elo_diff holding other features fixed (fit on real data once per test session via fixture, probe a feature sweep)
- [ ] Commit

### Task 8: Folds + evaluation CLI (`src/folds.py`, `src/evaluate.py`)

- [ ] `src/folds.py`: the four folds as data (cutoff date, test tournament filter fn). Test-set filter: competitive only, exact tournament names from data inspection ("FIFA World Cup", "UEFA Euro", "Copa América" — verify actual strings in data first)
- [ ] `src/evaluate.py` (`python -m src.evaluate`): for each fold — build features from full history (causal), train model on `date < cutoff`, fit ρ on last 4,000 competitive train matches (using model λs), predict test grids, compute RPS/LL/scoreline-LL + draw-rate calibration; same folds for baseline; write `results/milestone1.md` table
- [ ] Gate check in output: competitive 2022+ holdout RPS vs 0.1776; predicted vs actual draw rate
- [ ] Run full evaluation; commit code + report

### Task 9: README + checkpoint

- [ ] README.md: data provenance, foundation description (noting it was rebuilt — original was absent), leak-free conventions, how to run tests/eval
- [ ] Full `pytest` green; report metrics; **STOP for user review** (spec checkpoint)

---

## Self-Review Notes

- Spec coverage: M1 bullets all mapped (symmetric design→T7, grid+DC→T6, derived probs→T6, unit tests→T3/T6/T7, fold metrics vs baseline→T8, gates→T8/T9). Foundation reconstruction is additional scope, flagged.
- "One model per side" + "share one model": resolved as ONE shared model producing both λs (the long-format bullet is the operative design).
- Tournament name strings must be verified against the actual CSV before folds are coded (step in T8).
- ρ fit uses model-predicted λs on train tail (most recent 4,000 competitive train matches), per spec.
