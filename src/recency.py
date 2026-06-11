"""Recency-weighting experiment (user-requested Milestone 3 addition).

Question: does up-weighting the ongoing season — matches within 365 days
of the training cutoff — improve fold RPS with the best grid config?
Sample weights of those rows are multiplied by w in {1, 1.5, 2, 3, 5}.

Run: python -m src.recency      (appends an addendum to results/REPORT.md)
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.best_config import best_config
from src.confederations import add_confederation_features
from src.data import load_results
from src.dixon_coles import fit_rho, hda_probs, score_grids
from src.experiments import _CONFED_FEATS, FEATURE_SETS, REPORT_MD, RHO_WINDOW, cached_elo_ratings
from src.features import build_features
from src.folds import FOLDS
from src.metrics import outcome_index, rps
from src.model import GoalsModel

RECENCY_WINDOW_DAYS = 365
WEIGHTS = [1.0, 1.5, 2.0, 3.0, 5.0]


def recency_mult(dates: pd.Series, cutoff: pd.Timestamp, w: float) -> np.ndarray:
    recent = (cutoff - dates).dt.days <= RECENCY_WINDOW_DAYS
    return np.where(recent, w, 1.0)


def evaluate_weight(cfg: dict, feats: pd.DataFrame, results: pd.DataFrame, w: float) -> dict:
    features = FEATURE_SETS[cfg["feature_set"]]
    cats = [f for f in _CONFED_FEATS if f in features]
    fold_rps = {}
    for fold in FOLDS:
        cutoff = pd.Timestamp(fold.train_cutoff)
        train = feats[(feats["date"] >= cfg["window"]) & (feats["date"] < cutoff)]
        model = GoalsModel(
            lgb_params=cfg["lgb"], friendly_weight=cfg["friendly_weight"],
            features=features, categorical_features=cats,
        ).fit(train, weight_mult=recency_mult(train["date"], cutoff, w))

        train_m = results[(results["date"] >= cfg["window"]) & (results["date"] < cutoff)]
        comp_recent = train_m[~train_m["is_friendly"]].tail(RHO_WINDOW)
        lam_rho = model.predict_match_lambdas(
            feats[feats["match_id"].isin(comp_recent["match_id"])]
        ).merge(comp_recent[["match_id", "home_score", "away_score"]], on="match_id")
        rho = fit_rho(lam_rho["lam_home"], lam_rho["lam_away"],
                      lam_rho["home_score"], lam_rho["away_score"])

        test_m = results[fold.test_mask(results)]
        lam = model.predict_match_lambdas(feats[feats["match_id"].isin(test_m["match_id"])]).merge(
            test_m[["match_id", "home_score", "away_score"]], on="match_id"
        )
        probs = hda_probs(score_grids(lam["lam_home"], lam["lam_away"], rho))
        out = outcome_index(lam["home_score"].to_numpy(), lam["away_score"].to_numpy())
        fold_rps[fold.name] = rps(probs, out)
    return {"w": w, "mean_rps": float(np.mean(list(fold_rps.values()))), **fold_rps}


def main() -> None:
    cfg = best_config()
    results = load_results()
    feats = add_confederation_features(
        build_features(results, elo_ratings=cached_elo_ratings(results, cfg["elo"]))
    )
    rows = [evaluate_weight(cfg, feats, results, w) for w in WEIGHTS]
    table = pd.DataFrame(rows)
    print(table.to_string(index=False))

    best = table.sort_values("mean_rps").iloc[0]
    lines = [
        "",
        "## Addendum: recency weighting (ongoing season up-weighted)",
        "",
        f"Best grid config (`{cfg['config_id']}`); matches within {RECENCY_WINDOW_DAYS} days "
        "of the training cutoff get sample weight x w.",
        "",
        "| w | mean RPS | wc2018 | euro/copa21 | wc2022 | euro/copa24 |",
        "|---|---|---|---|---|---|",
    ]
    for _, r in table.iterrows():
        lines.append(
            f"| {r['w']} | {r['mean_rps']:.4f} | {r['wc2018']:.4f} "
            f"| {r['euro_copa_2021']:.4f} | {r['wc2022']:.4f} | {r['euro_copa_2024']:.4f} |"
        )
    verdict = (
        f"w={best['w']} is best (mean RPS {best['mean_rps']:.4f}). "
        if best["w"] != 1.0
        else "No recency weight beats w=1 — recency weighting is NOT adopted (negative result). "
    )
    lines += ["", verdict, ""]
    with open(REPORT_MD, "a") as fh:
        fh.write("\n".join(lines))
    print(f"\nappended addendum to {REPORT_MD}")


if __name__ == "__main__":
    main()
