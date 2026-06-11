# Milestone 3 — Tournament Simulator Implementation Plan (+ recency weighting)

> **For agentic workers:** REQUIRED SUB-SKILL: superpowers:executing-plans.

**Goal:** `python -m src.simulate --refresh` → re-pull data, retrain best grid config on everything through yesterday, predict unplayed WC2026 fixtures, run 10,000 Monte Carlo tournaments with the official 2026 format, write `results/forecast.md`. Idempotent; reruns after every matchday.

**User addition (validate first):** recency weighting — matches from the last 365 days before the training cutoff get sample weight × w, w ∈ {1, 1.5, 2, 3, 5}, validated on the 4 folds with the best grid config. Adopt arg-best w; report the result (negative results are results) in REPORT.md addendum.

### Task 1: Recency weighting
- `GoalsModel.fit(..., weight_mult=None)` — elementwise multiplier on the friendly-weight vector.
- `src/recency.py` experiment: best config × w grid on 4 folds → print + append `results/REPORT.md` addendum section. Test: weight_mult changes fitted model (smoke) + validation run committed.

### Task 2: Best-config loader
- `src/best_config.py`: read grid.csv, return argmin mean_rps row as the config dicts (elo/window/friendly/features/lgb). Used by simulate + recency. Test: returns config_id 14e15edd8552 on the committed grid.

### Task 3: 2026 format data (`src/wc2026.py`)
- Fetch official R32 bracket: 12 groups A-L, winners/runners-up slots + 8 best thirds with FIFA's allocation table (fetch from Wikipedia knockout-stage page; encode as data, cite source in docstring).
- Group standings rules: points, GD, GF, then (head-to-head omitted -> documented approximation) drawing of lots ≈ random tiebreak in MC; third-place ranking: points, GD, GF across groups.
- Tests: 48 teams, 12 groups × 4 from fixtures; allocation table covers every slot; bracket pairings reference valid slots.

### Task 4: Simulator (`src/simulate.py`)
- Retrain best config (+ chosen recency w) on all played matches through yesterday; rho on last 4k competitive.
- Current Elo snapshot for all teams (end of data) to build fixture features; form/rest from each team's latest rows; fixture feature builder = append unplayed fixtures to history with NaN target and reuse build_features pathway (leak-free by construction).
- Group stage: sample exact scores from each fixture's DC grid (10,000 runs, vectorized: pre-compute each match's 121-cell distribution, sample once per run).
- Played matches (after refresh) enter as fixed results; only unplayed fixtures sampled.
- Knockout: winner from grid conditional on decisive result; if drawn cell sampled -> extra time/shootout: P(home wins shootout) = logistic on elo_diff fit on data/shootouts.csv.
- Knockout fixtures beyond R32 derived from bracket; matches sampled with neutral=1 (except host nations at home venues — approximation: all knockouts neutral, hosts keep is_home only where results.csv marks them non-neutral; document).
- Output `results/forecast.md`: per-team advancement probs by round (group win, R32, R16, QF, SF, F, title), top-10 most likely finals, per-matchday fixture predictions (most likely score + H/D/A probs).
- `--refresh` flag: `data.refresh()` first. Idempotent: deterministic seed, regenerates whole file each run.
- Tests: grid sampling matches grid probs (chi-square-ish tolerance), standings logic on hand example, third-allocation on synthetic run, full mini-simulation (100 runs) produces probabilities summing sensibly (each group's advancement mass = 2 + thirds, title probs sum to 1).

### Task 5: README + checkpoint
- README: matchday refresh section. Final commit. Milestone 4: check ~/.kaggle credentials; if absent skip with note in REPORT.md.
