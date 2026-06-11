import numpy as np
import pandas as pd
import pytest

from src.data import load_results
from src.elo import Elo
from src.features import FEATURE_COLUMNS, build_features


@pytest.fixture(scope="module")
def results():
    return load_results()


def _mini_results():
    df = pd.DataFrame(
        [
            ("2020-01-01", "A", "B", 2, 0, "Friendly", False),
            ("2020-01-05", "A", "C", 1, 1, "Cup", True),
            ("2020-01-09", "B", "C", 0, 3, "Cup", False),
            ("2020-01-12", "C", "A", 1, 0, "Cup", False),
        ],
        columns=["date", "home_team", "away_team", "home_score", "away_score", "tournament", "neutral"],
    )
    df["date"] = pd.to_datetime(df["date"])
    df["is_friendly"] = df["tournament"] == "Friendly"
    df["match_id"] = range(len(df))
    return df


def test_no_temporal_leakage(results):
    """Altering a future match result must not change any earlier feature row.

    The altered match's own rows must also be unchanged: pre-kickoff
    features cannot depend on the match's own result.
    """
    cutoff = pd.Timestamp("2023-06-01")
    candidates = results[(results["date"] >= cutoff) & (results["date"] < "2023-07-01")]
    target_id = candidates["match_id"].iloc[0]
    target_date = candidates["date"].iloc[0]

    altered = results.copy()
    hs, aw = altered.loc[altered["match_id"] == target_id, ["home_score", "away_score"]].iloc[0]
    altered.loc[altered["match_id"] == target_id, ["home_score", "away_score"]] = [9, 0]
    assert not (hs == 9 and aw == 0)

    feats_a = build_features(results, Elo())
    feats_b = build_features(altered, Elo())

    mask = feats_a["date"] <= target_date
    cols = ["match_id", "side", "team", "opponent"] + FEATURE_COLUMNS
    pd.testing.assert_frame_equal(
        feats_a.loc[mask, cols].reset_index(drop=True),
        feats_b.loc[feats_b["date"] <= target_date, cols].reset_index(drop=True),
    )
    # And the future is genuinely different (sanity that the flip mattered).
    after = feats_a["date"] > target_date
    assert not feats_a.loc[after, "team_elo"].equals(feats_b.loc[after, "team_elo"])


def test_two_rows_per_match_and_target(results):
    feats = build_features(results.head(500), Elo())
    assert len(feats) == 1000
    counts = feats.groupby("match_id").size()
    assert (counts == 2).all()


def test_form_excludes_current_match():
    feats = build_features(_mini_results(), Elo())
    a = feats[feats["team"] == "A"].sort_values("date")
    # A's first match: no history.
    assert np.isnan(a.iloc[0]["team_form_pts5"])
    # A's second match: history = one win -> 3 points, 2 goals scored, 0 conceded.
    assert a.iloc[1]["team_form_pts5"] == 3.0
    assert a.iloc[1]["team_gs5"] == 2.0
    assert a.iloc[1]["team_gc5"] == 0.0
    # A's third match: mean of (win, draw) = 2 points.
    assert a.iloc[2]["team_form_pts5"] == 2.0


def test_is_home_semantics():
    feats = build_features(_mini_results(), Elo())
    m1 = feats[feats["match_id"] == 1]  # neutral venue
    assert (m1["is_home"] == 0).all()
    m2_home = feats[(feats["match_id"] == 2) & (feats["side"] == "home")]
    m2_away = feats[(feats["match_id"] == 2) & (feats["side"] == "away")]
    assert (m2_home["is_home"] == 1).all()
    assert (m2_away["is_home"] == 0).all()


def test_rest_days():
    feats = build_features(_mini_results(), Elo())
    a = feats[feats["team"] == "A"].sort_values("date")
    assert np.isnan(a.iloc[0]["team_rest_days"])
    assert a.iloc[1]["team_rest_days"] == 4.0
    assert a.iloc[2]["team_rest_days"] == 7.0


def test_opp_columns_mirror_team_columns(results):
    feats = build_features(results.head(2000), Elo())
    home = feats[feats["side"] == "home"].set_index("match_id")
    away = feats[feats["side"] == "away"].set_index("match_id")
    pd.testing.assert_series_equal(
        home["team_form_pts5"], away["opp_form_pts5"], check_names=False
    )
    pd.testing.assert_series_equal(
        home["opp_rest_days"], away["team_rest_days"], check_names=False
    )
    pd.testing.assert_series_equal(home["elo_diff"], -away["elo_diff"], check_names=False)
