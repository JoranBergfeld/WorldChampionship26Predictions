"""Symmetric LightGBM Poisson goals model.

One shared booster trained on the team/opponent long format (two rows per
match, ``is_home`` feature) predicts the expected goals lambda for any
side — home and away share parameters, doubling effective samples.

Monotone constraints encode the obvious football priors and make lambda
provably monotone in elo_diff: lambda rises with team_elo / elo_diff and
falls with opp_elo.
"""

from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd

from src.features import FEATURE_COLUMNS

_MONOTONE = {"team_elo": 1, "opp_elo": -1, "elo_diff": 1}

DEFAULT_PARAMS = {
    "objective": "poisson",
    "num_leaves": 31,
    "learning_rate": 0.05,
    "min_child_samples": 50,
    "verbosity": -1,
    "seed": 26,
}
DEFAULT_NUM_ROUNDS = 400
DEFAULT_FRIENDLY_WEIGHT = 0.5


class GoalsModel:
    def __init__(self, lgb_params: dict | None = None, num_rounds: int = DEFAULT_NUM_ROUNDS,
                 friendly_weight: float = DEFAULT_FRIENDLY_WEIGHT,
                 features: list[str] | None = None,
                 categorical_features: list[str] | None = None):
        self.features = list(features or FEATURE_COLUMNS)
        self.categorical_features = [f for f in (categorical_features or []) if f in self.features]
        self.params = {**DEFAULT_PARAMS, **(lgb_params or {})}
        self.params["monotone_constraints"] = [
            _MONOTONE.get(f, 0) for f in self.features
        ]
        self.num_rounds = num_rounds
        self.friendly_weight = friendly_weight
        self.booster: lgb.Booster | None = None

    def fit(self, long_df: pd.DataFrame, valid_df: pd.DataFrame | None = None,
            early_stopping_rounds: int | None = None,
            weight_mult: np.ndarray | None = None) -> "GoalsModel":
        """weight_mult: optional per-row multiplier on top of the friendly
        down-weighting (used for recency weighting)."""
        x = long_df[self.features].astype(float)
        y = long_df["goals"].to_numpy()
        w = np.where(long_df["is_friendly"].to_numpy() == 1, self.friendly_weight, 1.0)
        if weight_mult is not None:
            w = w * np.asarray(weight_mult, dtype=float)
        train_set = lgb.Dataset(
            x, label=y, weight=w, feature_name=self.features,
            categorical_feature=self.categorical_features or "auto",
        )
        kwargs: dict = {}
        if valid_df is not None and early_stopping_rounds:
            vx = valid_df[self.features].astype(float)
            vset = lgb.Dataset(vx, label=valid_df["goals"].to_numpy(), reference=train_set)
            kwargs["valid_sets"] = [vset]
            kwargs["callbacks"] = [lgb.early_stopping(early_stopping_rounds, verbose=False)]
        self.booster = lgb.train(self.params, train_set, num_boost_round=self.num_rounds, **kwargs)
        return self

    def predict_long(self, long_df: pd.DataFrame) -> np.ndarray:
        if self.booster is None:
            raise RuntimeError("fit first")
        lam = self.booster.predict(long_df[self.features].astype(float))
        return np.clip(lam, 1e-3, None)

    def predict_match_lambdas(self, long_df: pd.DataFrame) -> pd.DataFrame:
        """Pivot long-format predictions back to one row per match."""
        out = long_df[["match_id", "side"]].copy()
        out["lam"] = self.predict_long(long_df)
        wide = out.pivot(index="match_id", columns="side", values="lam")
        return wide.rename(columns={"home": "lam_home", "away": "lam_away"}).reset_index()
