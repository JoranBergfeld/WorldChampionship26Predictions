# Milestone 2 — Experiment Grid Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: superpowers:executing-plans. Builds on the M1 plan (2026-06-11-foundation-and-poisson-core.md).

**Goal:** Score all 7,776 grid cells (mean RPS over the 4 rolling-origin folds), produce tidy `results/grid.csv` + `results/REPORT.md`, including whether confederation features fix cross-confederation calibration.

**Grid axes (cartesian product):**
- Elo: k_base {20,32,48} × regress_per_year {0,0.1,0.2} × margin_mult {on,off} → 18
- Train window start: {1970,1990,2005}
- Friendly weight: {0.25,0.5,1.0}
- Feature set (cumulative ablation): elo_only → +form → +rest → +confed
- LightGBM: num_leaves {15,31,63} × lr {0.03,0.1} × min_child_samples {20,100} → 12

**Benchmark:** fit ≈0.7s (300 rounds, 75k rows, 2 threads); features+Elo build 0.1s/config. 31k fits ⇒ ~45-90 min with 8 process workers.

### Task 1: Confederations (`src/confederations.py`)
- Dict mapping all 336 team names → {UEFA, CONMEBOL, CONCACAF, CAF, AFC, OFC, OTHER}; CONIFA/regional sides → OTHER; historical entities → successor confed.
- `add_confederation_features(long_df)`: integer codes `team_confed`, `opp_confed`, `confed_matchup` (= team_code*7+opp_code, the pairwise matchup category) + `is_intercon` flag column helper for match frames.
- Tests: every team in results.csv mapped; all 48 WC2026 teams non-OTHER; matchup code bijective on (team,opp) pairs.

### Task 2: Model support
- `GoalsModel(categorical_features=[...])` → passed to lgb.Dataset; confed codes as categoricals. Early stopping already supported (fold-internal split by date: last 8% of train matches as valid).

### Task 3: Grid runner (`src/experiments.py`, CLI `python -m src.experiments`)
- Stable `config_id` = md5 of sorted-json config. Resumable: existing grid.csv rows skipped on restart.
- Features cached per Elo config in `.cache/features_<elo_key>.pkl`.
- Outer loop: 18 Elo configs; inner: 432 cells via ProcessPoolExecutor(8), worker initializer loads the cached feature pickle once, num_threads=1-2 per worker.
- Per cell × 4 folds: train (window, ablation columns, friendly weight, lgb params, early stop on last-8%-by-date internal split) → rho on last 4k competitive train → test grids → RPS/logloss/scoreline-LL/draw stats, plus the same restricted to inter-confederation test matches.
- Append one row per cell to results/grid.csv as jobs complete (main process only writes).
- Smoke test: 2-cell mini-grid, num_rounds=30, asserts csv rows + resumability skip.

### Task 4: Report (`results/REPORT.md`)
- Best config by mean RPS (+ top-10 table), marginal effect of each axis (mean RPS per level, holding the rest marginalized), ablation deltas, inter-confederation calibration with vs without confed features (matched configs), gate re-check (train<2022 all-competitive holdout) for the best config, failures/negative results stated.

### Checkpoint
- pytest green, grid complete (or any failures documented), REPORT.md written → stop for review before Milestone 3.
