"""Milestone 2 experiment grid.

Run:    python -m src.experiments              (resumable; appends to results/grid.csv)
        python -m src.experiments --report     (writes results/REPORT.md from grid.csv)
        python -m src.experiments --limit N    (first N pending cells, for smoke runs)

Grid axes (cartesian product, 7,776 cells):
  Elo:       k_base {20,32,48} x regress_per_year {0,0.1,0.2} x margin_mult {on,off}
  Window:    train start {1970, 1990, 2005}
  Friendly:  sample weight {0.25, 0.5, 1.0}
  Features:  elo -> +form -> +rest -> +confed (cumulative ablation)
  LightGBM:  num_leaves {15,31,63} x learning_rate {0.03,0.1} x min_child_samples {20,100}

Each cell is scored on mean RPS over the four rolling-origin folds. Elo
passes are cached by config hash in .cache/. Early stopping uses a
fold-internal split: the last 8% of the training window by date.
Inter-confederation metrics are recorded per cell for the calibration
analysis (see README on Elo inflation).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import pickle
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
CACHE_DIR = ROOT / ".cache"
GRID_CSV = ROOT / "results" / "grid.csv"
REPORT_MD = ROOT / "results" / "REPORT.md"

ELO_GRID = [
    {"k_base": k, "regress_per_year": r, "margin_mult": m}
    for k in (20, 32, 48)
    for r in (0.0, 0.1, 0.2)
    for m in (True, False)
]
WINDOWS = ["1970-01-01", "1990-01-01", "2005-01-01"]
FRIENDLY_WEIGHTS = [0.25, 0.5, 1.0]

_BASE_FEATS = ["is_home", "neutral", "is_friendly"]
_ELO_FEATS = ["team_elo", "opp_elo", "elo_diff"]
_FORM_FEATS = ["team_form_pts5", "opp_form_pts5", "team_gs5", "team_gc5", "opp_gs5", "opp_gc5"]
_REST_FEATS = ["team_rest_days", "opp_rest_days"]
_CONFED_FEATS = ["team_confed", "opp_confed", "confed_matchup"]

FEATURE_SETS = {
    "elo": _BASE_FEATS + _ELO_FEATS,
    "elo_form": _BASE_FEATS + _ELO_FEATS + _FORM_FEATS,
    "elo_form_rest": _BASE_FEATS + _ELO_FEATS + _FORM_FEATS + _REST_FEATS,
    "elo_form_rest_confed": _BASE_FEATS + _ELO_FEATS + _FORM_FEATS + _REST_FEATS + _CONFED_FEATS,
}

LGB_GRID = [
    {"num_leaves": nl, "learning_rate": lr, "min_child_samples": mc}
    for nl in (15, 31, 63)
    for lr in (0.03, 0.1)
    for mc in (20, 100)
]

MAX_ROUNDS = 600
EARLY_STOPPING = 50
INTERNAL_VALID_FRAC = 0.08
RHO_WINDOW = 4000

CSV_FIELDS = [
    "config_id", "k_base", "regress_per_year", "margin_mult", "window", "friendly_weight",
    "feature_set", "num_leaves", "learning_rate", "min_child_samples",
    "mean_rps", "rps_wc2018", "rps_euro_copa_2021", "rps_wc2022", "rps_euro_copa_2024",
    "mean_logloss", "mean_scoreline_ll", "draw_pred", "draw_actual",
    "intercon_n", "intercon_rps", "intercon_draw_pred", "intercon_draw_actual",
    "mean_best_iter", "runtime_s",
]


def all_configs() -> list[dict]:
    configs = []
    for elo_cfg, window, fw, fs, lgb_cfg in product(
        ELO_GRID, WINDOWS, FRIENDLY_WEIGHTS, FEATURE_SETS, LGB_GRID
    ):
        cfg = {
            "elo": elo_cfg,
            "window": window,
            "friendly_weight": fw,
            "feature_set": fs,
            "lgb": lgb_cfg,
        }
        cfg["config_id"] = config_id(cfg)
        configs.append(cfg)
    return configs


def config_id(cfg: dict) -> str:
    payload = {k: v for k, v in cfg.items() if k != "config_id"}
    return hashlib.md5(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:12]


def elo_cache_key(elo_cfg: dict) -> str:
    return f"k{elo_cfg['k_base']}_r{elo_cfg['regress_per_year']}_m{int(elo_cfg['margin_mult'])}"


def cached_elo_ratings(results: pd.DataFrame, elo_cfg: dict) -> pd.DataFrame:
    """Elo pass cached by config hash (the spec's resumability requirement)."""
    from src.elo import Elo

    CACHE_DIR.mkdir(exist_ok=True)
    path = CACHE_DIR / f"elo_{elo_cache_key(elo_cfg)}.pkl"
    if path.exists():
        with open(path, "rb") as fh:
            return pickle.load(fh)
    ratings = Elo(**elo_cfg).run(results)
    with open(path, "wb") as fh:
        pickle.dump(ratings, fh)
    return ratings


# ---------------------------------------------------------------------------
# Worker side. Globals are set once per worker via the pool initializer so the
# (results, features) frames are built once per process, not per cell.
_RESULTS: pd.DataFrame | None = None
_FEATS: pd.DataFrame | None = None
_FOLD_TEST_IDS: dict[str, np.ndarray] = {}
_INTERCON_IDS: set[int] = set()


def _init_worker(elo_cfg: dict) -> None:
    global _RESULTS, _FEATS, _FOLD_TEST_IDS, _INTERCON_IDS
    from src.confederations import add_confederation_features, is_intercontinental
    from src.data import load_results
    from src.features import build_features
    from src.folds import FOLDS

    _RESULTS = load_results()
    ratings = cached_elo_ratings(_RESULTS, elo_cfg)
    _FEATS = add_confederation_features(build_features(_RESULTS, elo_ratings=ratings))
    _FOLD_TEST_IDS = {
        fold.name: _RESULTS.loc[fold.test_mask(_RESULTS), "match_id"].to_numpy()
        for fold in FOLDS
    }
    intercon = is_intercontinental(_RESULTS["home_team"], _RESULTS["away_team"])
    _INTERCON_IDS = set(_RESULTS.loc[intercon, "match_id"])


def _run_cell(cfg: dict) -> dict:
    from src.dixon_coles import fit_rho, hda_probs, score_grids
    from src.folds import FOLDS
    from src.metrics import log_loss, outcome_index, rps, scoreline_log_likelihood
    from src.model import GoalsModel

    t0 = time.time()
    results, feats = _RESULTS, _FEATS
    features = FEATURE_SETS[cfg["feature_set"]]
    cats = [f for f in _CONFED_FEATS if f in features]

    fold_rps, fold_ll, fold_sll, best_iters = {}, [], [], []
    pooled_probs, pooled_out, pooled_ids = [], [], []

    for fold in FOLDS:
        train = feats[(feats["date"] >= cfg["window"]) & (feats["date"] < fold.train_cutoff)]
        split_date = train["date"].quantile(1.0 - INTERNAL_VALID_FRAC)
        core, valid = train[train["date"] < split_date], train[train["date"] >= split_date]
        model = GoalsModel(
            lgb_params={**cfg["lgb"], "num_threads": 1},
            num_rounds=MAX_ROUNDS,
            friendly_weight=cfg["friendly_weight"],
            features=features,
            categorical_features=cats,
        ).fit(core, valid_df=valid, early_stopping_rounds=EARLY_STOPPING)
        best_iters.append(model.booster.best_iteration or MAX_ROUNDS)

        train_m = results[(results["date"] >= cfg["window"]) & (results["date"] < fold.train_cutoff)]
        comp_recent = train_m[~train_m["is_friendly"]].tail(RHO_WINDOW)
        lam_rho = model.predict_match_lambdas(
            feats[feats["match_id"].isin(comp_recent["match_id"])]
        ).merge(comp_recent[["match_id", "home_score", "away_score"]], on="match_id")
        rho = fit_rho(lam_rho["lam_home"], lam_rho["lam_away"],
                      lam_rho["home_score"], lam_rho["away_score"])

        test_ids = _FOLD_TEST_IDS[fold.name]
        lam = model.predict_match_lambdas(feats[feats["match_id"].isin(test_ids)]).merge(
            results[["match_id", "home_score", "away_score"]], on="match_id"
        )
        grids = score_grids(lam["lam_home"], lam["lam_away"], rho)
        probs = hda_probs(grids)
        out = outcome_index(lam["home_score"].to_numpy(), lam["away_score"].to_numpy())
        fold_rps[fold.name] = rps(probs, out)
        fold_ll.append(log_loss(probs, out))
        fold_sll.append(scoreline_log_likelihood(
            grids, lam["home_score"].to_numpy(), lam["away_score"].to_numpy()))
        pooled_probs.append(probs)
        pooled_out.append(out)
        pooled_ids.append(lam["match_id"].to_numpy())

    probs = np.vstack(pooled_probs)
    out = np.concatenate(pooled_out)
    ids = np.concatenate(pooled_ids)
    inter = np.isin(ids, list(_INTERCON_IDS))

    row = {
        "config_id": cfg["config_id"],
        **cfg["elo"],
        "window": cfg["window"][:4],
        "friendly_weight": cfg["friendly_weight"],
        "feature_set": cfg["feature_set"],
        **cfg["lgb"],
        "mean_rps": float(np.mean(list(fold_rps.values()))),
        **{f"rps_{k}": v for k, v in fold_rps.items()},
        "mean_logloss": float(np.mean(fold_ll)),
        "mean_scoreline_ll": float(np.mean(fold_sll)),
        "draw_pred": float(probs[:, 1].mean()),
        "draw_actual": float((out == 1).mean()),
        "intercon_n": int(inter.sum()),
        "intercon_rps": rps(probs[inter], out[inter]) if inter.any() else float("nan"),
        "intercon_draw_pred": float(probs[inter, 1].mean()) if inter.any() else float("nan"),
        "intercon_draw_actual": float((out[inter] == 1).mean()) if inter.any() else float("nan"),
        "mean_best_iter": float(np.mean(best_iters)),
        "runtime_s": round(time.time() - t0, 2),
    }
    return row


# ---------------------------------------------------------------------------


def load_done_ids(path: Path = GRID_CSV) -> set[str]:
    if not path.exists():
        return set()
    return set(pd.read_csv(path, usecols=["config_id"])["config_id"])


def run_grid(configs: list[dict] | None = None, out_path: Path = GRID_CSV,
             workers: int = 8, limit: int | None = None) -> int:
    """Run all pending cells; returns number of cells completed this call."""
    configs = configs if configs is not None else all_configs()
    done = load_done_ids(out_path)
    pending = [c for c in configs if c["config_id"] not in done]
    if limit:
        pending = pending[:limit]
    if not pending:
        print("grid complete — nothing to do")
        return 0
    print(f"{len(pending)} cells pending ({len(done)} done)")

    # Pre-warm Elo caches serially to avoid duplicate work in workers.
    from src.data import load_results
    results = load_results()
    for elo_cfg in ELO_GRID:
        cached_elo_ratings(results, elo_cfg)

    out_path.parent.mkdir(exist_ok=True)
    new_file = not out_path.exists()
    completed = 0
    t_start = time.time()
    by_elo: dict[str, list[dict]] = {}
    for c in pending:
        by_elo.setdefault(elo_cache_key(c["elo"]), []).append(c)

    with open(out_path, "a", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=CSV_FIELDS)
        if new_file:
            writer.writeheader()
        for elo_key, cells in by_elo.items():
            with ProcessPoolExecutor(
                max_workers=workers, initializer=_init_worker, initargs=(cells[0]["elo"],)
            ) as pool:
                futures = {pool.submit(_run_cell, c): c for c in cells}
                for fut in as_completed(futures):
                    cfg = futures[fut]
                    try:
                        row = fut.result()
                    except Exception as exc:  # log and continue; cell stays pending
                        print(f"FAILED {cfg['config_id']}: {exc!r}")
                        continue
                    writer.writerow(row)
                    fh.flush()
                    completed += 1
                    if completed % 50 == 0:
                        rate = completed / (time.time() - t_start)
                        eta = (len(pending) - completed) / rate / 60
                        print(f"{completed}/{len(pending)} cells, {rate:.1f}/s, ETA {eta:.0f} min")
    print(f"completed {completed} cells in {(time.time()-t_start)/60:.1f} min")
    return completed


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--report", action="store_true", help="write REPORT.md from grid.csv")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()
    if args.report:
        from src.report import write_report

        write_report()
    else:
        run_grid(workers=args.workers, limit=args.limit)


if __name__ == "__main__":
    main()
