"""Leak-free feature table in team/opponent long format.

Every match contributes two rows (one per side, ``side`` in {home, away}).
The target ``goals`` is the goals scored by ``team`` in that match. All
feature columns are computable strictly pre-kickoff:

- Elo ratings are pre-match (see src/elo.py).
- Form features are rolling means over the team's *previous* 5 matches
  (shift(1) before rolling, so the current match never feeds itself).
- rest_days is the gap to the team's previous match, clipped at 60 days.

First appearances yield NaN form/rest values; LightGBM consumes NaN
natively and the logistic baseline only uses Elo.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.elo import Elo

FORM_WINDOW = 5
REST_CLIP_DAYS = 60.0

FEATURE_COLUMNS = [
    "is_home",
    "neutral",
    "is_friendly",
    "team_elo",
    "opp_elo",
    "elo_diff",
    "team_form_pts5",
    "opp_form_pts5",
    "team_gs5",
    "team_gc5",
    "opp_gs5",
    "opp_gc5",
    "team_rest_days",
    "opp_rest_days",
]


def _long_frame(results: pd.DataFrame, elo_ratings: pd.DataFrame) -> pd.DataFrame:
    m = results.merge(elo_ratings, on="match_id", validate="1:1")
    home = pd.DataFrame(
        {
            "match_id": m["match_id"],
            "date": m["date"],
            "side": "home",
            "team": m["home_team"],
            "opponent": m["away_team"],
            "is_home": (~m["neutral"]).astype(int),
            "neutral": m["neutral"].astype(int),
            "is_friendly": m["is_friendly"].astype(int),
            "team_elo": m["elo_home"],
            "opp_elo": m["elo_away"],
            "goals": m["home_score"],
            "goals_against": m["away_score"],
        }
    )
    away = pd.DataFrame(
        {
            "match_id": m["match_id"],
            "date": m["date"],
            "side": "away",
            "team": m["away_team"],
            "opponent": m["home_team"],
            "is_home": 0,
            "neutral": m["neutral"].astype(int),
            "is_friendly": m["is_friendly"].astype(int),
            "team_elo": m["elo_away"],
            "opp_elo": m["elo_home"],
            "goals": m["away_score"],
            "goals_against": m["home_score"],
        }
    )
    long = pd.concat([home, away], ignore_index=True)
    return long.sort_values(["date", "match_id", "side"], kind="stable").reset_index(drop=True)


def _add_team_history(long: pd.DataFrame) -> pd.DataFrame:
    long = long.copy()
    pts = np.where(
        long["goals"] > long["goals_against"],
        3.0,
        np.where(long["goals"] == long["goals_against"], 1.0, 0.0),
    )
    long["_pts"] = pts
    grp = long.groupby("team", sort=False)

    def prev_roll(col: str) -> pd.Series:
        return grp[col].transform(
            lambda s: s.shift(1).rolling(FORM_WINDOW, min_periods=1).mean()
        )

    long["team_form_pts5"] = prev_roll("_pts")
    long["team_gs5"] = prev_roll("goals")
    long["team_gc5"] = prev_roll("goals_against")
    prev_date = grp["date"].shift(1)
    long["team_rest_days"] = (
        (long["date"] - prev_date).dt.total_seconds() / 86400.0
    ).clip(upper=REST_CLIP_DAYS)
    return long.drop(columns=["_pts"])


def build_features(results: pd.DataFrame, elo: Elo | None = None,
                   elo_ratings: pd.DataFrame | None = None) -> pd.DataFrame:
    """Build the long-format feature table for played matches.

    Pass either an Elo engine (ratings computed here) or a precomputed
    ``elo_ratings`` frame (match_id, elo_home, elo_away) — the experiment
    grid caches Elo passes and uses the latter.
    """
    if elo_ratings is None:
        elo_ratings = (elo or Elo()).run(results)
    long = _long_frame(results, elo_ratings)
    long = _add_team_history(long)

    opp_stats = long[
        ["match_id", "team", "team_form_pts5", "team_gs5", "team_gc5", "team_rest_days"]
    ].rename(
        columns={
            "team": "opponent",
            "team_form_pts5": "opp_form_pts5",
            "team_gs5": "opp_gs5",
            "team_gc5": "opp_gc5",
            "team_rest_days": "opp_rest_days",
        }
    )
    long = long.merge(opp_stats, on=["match_id", "opponent"], validate="1:1")
    long["elo_diff"] = long["team_elo"] - long["opp_elo"]
    return long
