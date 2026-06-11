import pandas as pd

from src.data import load_fixtures, load_results


def test_results_sorted_and_complete():
    df = load_results()
    assert df["date"].is_monotonic_increasing
    assert df["home_score"].notna().all()
    assert df["away_score"].notna().all()
    assert df["match_id"].is_unique


def test_friendly_flag():
    df = load_results()
    assert (df.loc[df["is_friendly"], "tournament"] == "Friendly").all()
    assert not (df.loc[~df["is_friendly"], "tournament"] == "Friendly").any()


def test_fixtures_are_unplayed_and_disjoint():
    results = load_results()
    fixtures = load_fixtures()
    assert fixtures["home_score"].isna().all()
    assert set(fixtures["match_id"]).isdisjoint(set(results["match_id"]))
