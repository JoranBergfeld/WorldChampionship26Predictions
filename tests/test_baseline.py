import numpy as np
import pytest

from src.baseline import LogisticBaseline


def test_baseline_learns_elo_direction():
    rng = np.random.default_rng(42)
    n = 5000
    elo_diff = rng.normal(0, 200, n)
    neutral = np.ones(n)
    # Synthetic generator: stronger team wins more, draws ~25% baseline.
    p_home = 1 / (1 + 10 ** (-elo_diff / 400))
    u = rng.uniform(0, 1, n)
    draws = rng.uniform(0, 1, n) < 0.25
    outcomes = np.where(draws, 1, np.where(u < p_home, 0, 2))

    model = LogisticBaseline().fit(elo_diff, neutral, outcomes)
    probs = model.predict_proba(np.array([300.0, -300.0]), np.array([1.0, 1.0]))
    assert probs[0, 0] > probs[0, 2]  # big favourite at home end
    assert probs[1, 2] > probs[1, 0]
    np.testing.assert_allclose(probs.sum(axis=1), 1.0, atol=1e-9)


def test_baseline_produces_draws():
    rng = np.random.default_rng(0)
    n = 3000
    elo_diff = rng.normal(0, 150, n)
    neutral = np.zeros(n)
    outcomes = rng.integers(0, 3, n)  # uniform world
    model = LogisticBaseline().fit(elo_diff, neutral, outcomes)
    probs = model.predict_proba(elo_diff, neutral)
    assert probs[:, 1].mean() == pytest.approx(1 / 3, abs=0.05)
