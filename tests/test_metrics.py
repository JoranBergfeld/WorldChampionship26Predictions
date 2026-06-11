import numpy as np
import pytest

from src.metrics import (
    calibration_table,
    log_loss,
    outcome_index,
    rps,
    scoreline_log_likelihood,
)


def test_rps_perfect_forecast_is_zero():
    assert rps(np.array([[1.0, 0.0, 0.0]]), np.array([0])) == 0.0
    assert rps(np.array([[0.0, 0.0, 1.0]]), np.array([2])) == 0.0


def test_rps_uniform_forecast_hand_computed():
    # p = (1/3,1/3,1/3), home win: cum p = (1/3, 2/3, 1), cum o = (1,1,1)
    # -> ((1/3-1)^2 + (2/3-1)^2 + 0) / 2 = (4/9 + 1/9)/2 = 5/18
    assert rps(np.array([[1 / 3, 1 / 3, 1 / 3]]), np.array([0])) == pytest.approx(5 / 18)
    # draw: cum o = (0,1,1) -> ((1/3)^2 + (2/3-1)^2)/2 = (1/9+1/9)/2 = 1/9
    assert rps(np.array([[1 / 3, 1 / 3, 1 / 3]]), np.array([1])) == pytest.approx(1 / 9)


def test_rps_rewards_ordinal_closeness():
    # Mass adjacent to the truth scores better than mass at the far end.
    near = rps(np.array([[0.0, 1.0, 0.0]]), np.array([0]))
    far = rps(np.array([[0.0, 0.0, 1.0]]), np.array([0]))
    assert near < far


def test_log_loss_known_value():
    assert log_loss(np.array([[0.5, 0.3, 0.2]]), np.array([0])) == pytest.approx(-np.log(0.5))


def test_outcome_index():
    h = np.array([2, 1, 0])
    a = np.array([0, 1, 3])
    assert outcome_index(h, a).tolist() == [0, 1, 2]


def test_scoreline_log_likelihood_and_clipping():
    grid = np.full((1, 11, 11), 0.0)
    grid[0, 2, 1] = 0.25
    grid[0, 10, 9] = 0.1
    assert scoreline_log_likelihood(grid, [2], [1]) == pytest.approx(np.log(0.25))
    # goals clip per axis: 12-9 lands on the (10, 9) cell
    assert scoreline_log_likelihood(grid, [12], [9]) == pytest.approx(np.log(0.1))


def test_calibration_table_recovers_rates():
    rng = np.random.default_rng(0)
    p = rng.uniform(0, 1, 20000)
    hit = rng.uniform(0, 1, 20000) < p
    rows = calibration_table(p, hit, n_bins=5)
    for row in rows:
        assert row["observed_rate"] == pytest.approx(row["mean_predicted"], abs=0.03)
