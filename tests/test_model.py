import numpy as np
import pandas as pd
import pytest

from src.data import load_results
from src.elo import Elo
from src.features import FEATURE_COLUMNS, build_features
from src.model import GoalsModel


@pytest.fixture(scope="module")
def fitted():
    results = load_results()
    feats = build_features(results, Elo())
    train = feats[feats["date"] < "2015-01-01"]
    model = GoalsModel(num_rounds=150).fit(train)
    return model, feats


def test_lambda_monotone_in_elo_diff(fitted):
    model, feats = fitted
    probe = feats[FEATURE_COLUMNS].median(numeric_only=True).to_frame().T
    probe = pd.concat([probe] * 41, ignore_index=True)
    diffs = np.linspace(-500, 500, 41)
    probe["elo_diff"] = diffs
    probe["team_elo"] = 1500 + diffs / 2
    probe["opp_elo"] = 1500 - diffs / 2
    lam = model.predict_long(probe.assign(match_id=0, side="home"))
    assert np.all(np.diff(lam) >= -1e-9)
    assert lam[-1] > lam[0]  # strictly more goals expected for a much stronger team


def test_lambdas_in_sane_range(fitted):
    model, feats = fitted
    test = feats[(feats["date"] >= "2015-01-01") & (feats["date"] < "2016-01-01")]
    lam = model.predict_long(test)
    assert lam.min() > 0.05
    assert lam.max() < 8.0
    assert 0.8 < lam.mean() < 2.2


def test_predict_match_lambdas_shape(fitted):
    model, feats = fitted
    test = feats[(feats["date"] >= "2015-01-01") & (feats["date"] < "2015-03-01")]
    wide = model.predict_match_lambdas(test)
    assert set(wide.columns) == {"match_id", "lam_home", "lam_away"}
    assert len(wide) == test["match_id"].nunique()
    assert wide[["lam_home", "lam_away"]].notna().all().all()
