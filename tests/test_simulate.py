import numpy as np
import pandas as pd
import pytest

from src.data import load_fixtures, load_results
from src.simulate import (
    ROUND_LABELS,
    TEAM_TO_GROUP,
    PairingPredictor,
    simulate,
    train_artifacts,
)

ASOF = pd.Timestamp("2026-06-11")
RUNS = 200


@pytest.fixture(scope="module")
def artifacts():
    cfg, model, rho, snapshot, shootout = train_artifacts(ASOF)
    return PairingPredictor(model, rho, snapshot), shootout


@pytest.fixture(scope="module")
def sim_result(artifacts):
    predictor, shootout = artifacts
    fixtures = load_fixtures()
    results = load_results()
    played = results[(results["tournament"] == "FIFA World Cup") & (results["date"] >= "2026-06-01")]
    return simulate(predictor, shootout, fixtures, played, runs=RUNS, seed=1), predictor


def test_snapshot_covers_all_wc_teams(artifacts):
    predictor, _ = artifacts
    missing = [t for t in TEAM_TO_GROUP if t not in predictor.snap.index]
    assert missing == []


def test_pairing_grid_properties(artifacts):
    predictor, _ = artifacts
    g = predictor.grid("Brazil", "Haiti", neutral=True)
    assert g.sum() == pytest.approx(1.0)
    assert np.tril(g, -1).sum() > np.triu(g, 1).sum()  # Brazil favoured
    assert predictor.grid("Brazil", "Haiti", True) is g  # cached


def test_shootout_probability_monotone(artifacts):
    _, shootout = artifacts
    assert 0.0 < shootout(-400) < shootout(0) < shootout(400) < 1.0
    assert shootout(0) == pytest.approx(0.5, abs=0.1)


def test_simulation_conservation(sim_result):
    (reach, finals, group_wins), _ = sim_result
    # one champion per run
    champ_idx = ROUND_LABELS.index("champion")
    assert sum(reach[t][champ_idx] for t in reach) == RUNS
    # two finalists per run
    f_idx = ROUND_LABELS.index("F")
    assert sum(reach[t][f_idx] for t in reach) == 2 * RUNS
    assert sum(finals.values()) == RUNS
    # 32 R32 participants per run
    r32_idx = ROUND_LABELS.index("R32")
    assert sum(reach[t][r32_idx] for t in reach) == 32 * RUNS
    # exactly one group winner per group per run
    assert sum(group_wins.values()) == 12 * RUNS
    # top two of each group always reach R32: every group winner count <= its R32 count
    for t, n in group_wins.items():
        assert reach[t][r32_idx] >= n


def test_rounds_are_nested(sim_result):
    (reach, _, _), _ = sim_result
    for t, r in reach.items():
        # R32 >= R16 >= QF >= SF >= F >= champion
        for i in range(len(ROUND_LABELS) - 1):
            assert r[i] >= r[i + 1], (t, r)


def test_favourites_beat_minnows_in_reach(sim_result):
    (reach, _, _), _ = sim_result
    r16 = ROUND_LABELS.index("R16")
    assert reach["Spain"][r16] > reach["Cape Verde"][r16]
    assert reach["France"][r16] > reach["Iraq"][r16]
