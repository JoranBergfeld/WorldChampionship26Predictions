from src.confederations import (
    CONFED_CODE,
    CONFEDERATIONS,
    CONFEDS,
    add_confederation_features,
    is_intercontinental,
)
from src.data import load_fixtures, load_results
from src.elo import Elo
from src.features import build_features


def test_every_team_in_dataset_is_mapped():
    df = load_results()
    teams = set(df["home_team"]) | set(df["away_team"])
    unmapped = sorted(t for t in teams if t not in CONFEDERATIONS)
    assert unmapped == [], f"unmapped teams: {unmapped}"


def test_wc2026_teams_have_real_confederations():
    fx = load_fixtures()
    teams = set(fx["home_team"]) | set(fx["away_team"])
    bad = sorted(t for t in teams if CONFEDERATIONS.get(t, "OTHER") == "OTHER")
    assert bad == [], f"WC2026 teams mapped to OTHER: {bad}"


def test_spot_checks():
    assert CONFEDERATIONS["Brazil"] == "CONMEBOL"
    assert CONFEDERATIONS["Australia"] == "AFC"
    assert CONFEDERATIONS["Israel"] == "UEFA"
    assert CONFEDERATIONS["Guyana"] == "CONCACAF"
    assert CONFEDERATIONS["Yugoslavia"] == "UEFA"
    assert CONFEDERATIONS["Padania"] == "OTHER"


def test_matchup_code_is_bijective():
    n = len(CONFEDS)
    seen = {}
    for a in range(n):
        for b in range(n):
            code = a * n + b
            assert code not in seen
            seen[code] = (a, b)
    assert len(seen) == n * n


def test_add_confederation_features_roundtrip():
    results = load_results().tail(2000)
    feats = build_features(results.reset_index(drop=True), Elo())
    out = add_confederation_features(feats)
    assert out["team_confed"].between(0, 6).all()
    assert (out["confed_matchup"] == out["team_confed"] * 7 + out["opp_confed"]).all()
    # home and away rows of one match mirror each other
    home = out[out["side"] == "home"].set_index("match_id")
    away = out[out["side"] == "away"].set_index("match_id")
    assert (home["team_confed"] == away["opp_confed"]).all()


def test_is_intercontinental():
    import pandas as pd

    home = pd.Series(["Brazil", "France"])
    away = pd.Series(["Argentina", "Japan"])
    assert is_intercontinental(home, away).tolist() == [False, True]
