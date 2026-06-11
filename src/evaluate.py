"""Milestone 1 evaluation: Poisson+DC model vs logistic baseline, per fold.

Run: python -m src.evaluate
Writes results/milestone1.md.

Per fold: the model trains only on matches before the fold cutoff
(window start 1970 by default). Features are built causally over the full
history (a test match's features use only strictly earlier matches, which
is legitimate pre-kickoff information). rho is fit by MLE on the most
recent 4,000 competitive matches of the training window, using the fitted
model's lambdas.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.baseline import LogisticBaseline
from src.data import load_results
from src.dixon_coles import fit_rho, hda_probs, score_grids
from src.elo import Elo
from src.features import build_features
from src.folds import DEFAULT_TRAIN_START, FOLDS
from src.metrics import log_loss, outcome_index, rps, scoreline_log_likelihood
from src.model import GoalsModel

RHO_WINDOW = 4000
GATE_RPS = 0.1776
GATE_CUTOFF = "2022-01-01"


def _long_lambdas(model: GoalsModel, feats: pd.DataFrame, match_ids: pd.Series) -> pd.DataFrame:
    rows = feats[feats["match_id"].isin(match_ids)]
    return model.predict_match_lambdas(rows)


def evaluate_fold(fold, results: pd.DataFrame, feats: pd.DataFrame,
                  train_start: str = DEFAULT_TRAIN_START) -> dict:
    train_matches = results[fold.train_mask(results, train_start)]
    test_matches = results[fold.test_mask(results)].copy()

    train_long = feats[feats["match_id"].isin(train_matches["match_id"])]
    model = GoalsModel().fit(train_long)

    comp_recent = train_matches[~train_matches["is_friendly"]].tail(RHO_WINDOW)
    lam_rho = _long_lambdas(model, feats, comp_recent["match_id"]).merge(
        comp_recent[["match_id", "home_score", "away_score"]], on="match_id"
    )
    rho = fit_rho(
        lam_rho["lam_home"], lam_rho["lam_away"], lam_rho["home_score"], lam_rho["away_score"]
    )

    lam_test = _long_lambdas(model, feats, test_matches["match_id"]).merge(
        test_matches[["match_id", "home_score", "away_score"]], on="match_id"
    )
    grids = score_grids(lam_test["lam_home"], lam_test["lam_away"], rho)
    probs = hda_probs(grids)
    outcomes = outcome_index(
        lam_test["home_score"].to_numpy(), lam_test["away_score"].to_numpy()
    )

    # Baseline on the same train window, match-level.
    elo_cols = feats[(feats["side"] == "home")][["match_id", "team_elo", "opp_elo"]]
    train_b = train_matches.merge(elo_cols, on="match_id")
    test_b = test_matches.merge(elo_cols, on="match_id")
    train_b["neutral"] = train_b["neutral"].astype(float)
    test_b["neutral"] = test_b["neutral"].astype(float)
    base_out = outcome_index(train_b["home_score"].to_numpy(), train_b["away_score"].to_numpy())
    baseline = LogisticBaseline().fit(
        (train_b["team_elo"] - train_b["opp_elo"]).to_numpy(),
        train_b["neutral"].to_numpy(),
        base_out,
    )
    bprobs = baseline.predict_proba(
        (test_b["team_elo"] - test_b["opp_elo"]).to_numpy(), test_b["neutral"].to_numpy()
    )
    boutcomes = outcome_index(test_b["home_score"].to_numpy(), test_b["away_score"].to_numpy())

    return {
        "fold": fold.name,
        "n_test": len(test_matches),
        "rho": rho,
        "model_rps": rps(probs, outcomes),
        "model_logloss": log_loss(probs, outcomes),
        "model_scoreline_ll": scoreline_log_likelihood(
            grids, lam_test["home_score"].to_numpy(), lam_test["away_score"].to_numpy()
        ),
        "model_draw_pred": float(probs[:, 1].mean()),
        "baseline_rps": rps(bprobs, boutcomes),
        "baseline_logloss": log_loss(bprobs, boutcomes),
        "baseline_draw_pred": float(bprobs[:, 1].mean()),
        "actual_draw_rate": float((outcomes == 1).mean()),
        "probs": probs,
        "outcomes": outcomes,
    }


def evaluate_gate(results: pd.DataFrame, feats: pd.DataFrame) -> dict:
    """Regression gate: train < 2022, test ALL competitive matches 2022+.

    This reproduces the holdout the quoted baseline figure (RPS 0.1776)
    refers to — its actual draw rate is ~22%, matching the spec. The
    tournament folds above are a harder, balanced-opponent evaluation and
    naturally score higher RPS.
    """
    train_m = results[(results["date"] >= DEFAULT_TRAIN_START) & (results["date"] < GATE_CUTOFF)]
    test_m = results[(results["date"] >= GATE_CUTOFF) & (~results["is_friendly"])]

    train_long = feats[feats["match_id"].isin(train_m["match_id"])]
    model = GoalsModel().fit(train_long)
    comp_recent = train_m[~train_m["is_friendly"]].tail(RHO_WINDOW)
    lam_rho = _long_lambdas(model, feats, comp_recent["match_id"]).merge(
        comp_recent[["match_id", "home_score", "away_score"]], on="match_id"
    )
    rho = fit_rho(
        lam_rho["lam_home"], lam_rho["lam_away"], lam_rho["home_score"], lam_rho["away_score"]
    )
    lam_test = _long_lambdas(model, feats, test_m["match_id"]).merge(
        test_m[["match_id", "home_score", "away_score"]], on="match_id"
    )
    grids = score_grids(lam_test["lam_home"], lam_test["lam_away"], rho)
    probs = hda_probs(grids)
    outcomes = outcome_index(
        lam_test["home_score"].to_numpy(), lam_test["away_score"].to_numpy()
    )

    elo_cols = feats[feats["side"] == "home"][["match_id", "team_elo", "opp_elo"]]
    tr = train_m.merge(elo_cols, on="match_id")
    te = test_m.merge(elo_cols, on="match_id")
    base = LogisticBaseline().fit(
        (tr["team_elo"] - tr["opp_elo"]).to_numpy(),
        tr["neutral"].astype(float).to_numpy(),
        outcome_index(tr["home_score"].to_numpy(), tr["away_score"].to_numpy()),
    )
    bprobs = base.predict_proba(
        (te["team_elo"] - te["opp_elo"]).to_numpy(), te["neutral"].astype(float).to_numpy()
    )
    return {
        "n": len(test_m),
        "rho": rho,
        "model_rps": rps(probs, outcomes),
        "baseline_rps": rps(bprobs, outcomes),
        "draw_pred": float(probs[:, 1].mean()),
        "draw_actual": float((outcomes == 1).mean()),
    }


def main() -> None:
    results = load_results()
    feats = build_features(results, Elo())
    rows = [evaluate_fold(fold, results, feats) for fold in FOLDS]
    gate = evaluate_gate(results, feats)

    lines = [
        "# Milestone 1 — Poisson + Dixon-Coles vs logistic baseline",
        "",
        "Model: shared symmetric LightGBM Poisson (default params, friendly weight 0.5,",
        "train window start 1970), DC rho fit on last 4,000 competitive train matches per fold.",
        "",
        "| fold | n | rho | RPS model | RPS baseline | logloss model | logloss baseline | scoreline LL | draw pred | draw actual |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        lines.append(
            f"| {r['fold']} | {r['n_test']} | {r['rho']:.3f} | {r['model_rps']:.4f} "
            f"| {r['baseline_rps']:.4f} | {r['model_logloss']:.4f} | {r['baseline_logloss']:.4f} "
            f"| {r['model_scoreline_ll']:.4f} | {r['model_draw_pred']:.3f} | {r['actual_draw_rate']:.3f} |"
        )
    mean_model = float(np.mean([r["model_rps"] for r in rows]))
    mean_base = float(np.mean([r["baseline_rps"] for r in rows]))
    lines += [
        "",
        f"Mean RPS across folds: model **{mean_model:.4f}**, baseline **{mean_base:.4f}**.",
        "",
        "## Regression gate (train < 2022, test = all competitive matches 2022+)",
        "",
        f"- n = {gate['n']}, rho = {gate['rho']:.3f}",
        f"- Model RPS = **{gate['model_rps']:.4f}** (gate: <= {GATE_RPS}) -> "
        f"{'PASS' if gate['model_rps'] <= GATE_RPS else 'FAIL'}",
        f"- Baseline RPS = {gate['baseline_rps']:.4f} (quoted reference: 0.1776)",
        f"- Draw rate: predicted {gate['draw_pred']:.3f} vs actual {gate['draw_actual']:.3f} "
        "(gate: nonzero, roughly calibrated vs ~0.22)",
        "",
        "Note: the tournament folds are a harder evaluation (balanced opponents,",
        "neutral venues), hence higher RPS than the all-competitive gate holdout.",
        "",
    ]
    report = "\n".join(lines)
    out = Path(__file__).resolve().parent.parent / "results" / "milestone1.md"
    out.parent.mkdir(exist_ok=True)
    out.write_text(report)
    print(report)


if __name__ == "__main__":
    main()
