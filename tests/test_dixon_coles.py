import numpy as np
import pytest
from scipy.stats import poisson

from src.dixon_coles import fit_rho, grid_outcomes, hda_probs, score_grid, score_grids, tau


def test_grid_sums_to_one():
    for lh, la, rho in [(1.4, 1.1, 0.0), (2.5, 0.3, -0.1), (0.8, 0.8, 0.15)]:
        assert score_grid(lh, la, rho).sum() == pytest.approx(1.0)


def test_rho_zero_matches_plain_poisson_product():
    lh, la = 1.6, 1.2
    grid = score_grid(lh, la, rho=0.0)
    goals = np.arange(11)
    expected = np.outer(poisson.pmf(goals, lh), poisson.pmf(goals, la))
    expected /= expected.sum()
    np.testing.assert_allclose(grid, expected, rtol=1e-12)


def test_dc_adjustment_preserves_marginals_reasonably():
    lh, la, rho = 1.4, 1.1, -0.1
    plain = score_grid(lh, la, 0.0)
    adj = score_grid(lh, la, rho)
    for axis in (0, 1):
        drift = np.abs(adj.sum(axis=axis) - plain.sum(axis=axis)).sum()
        assert drift < 0.02


def test_dc_negative_rho_boosts_draw_cells():
    plain = score_grid(1.4, 1.1, 0.0)
    adj = score_grid(1.4, 1.1, -0.1)
    assert adj[0, 0] > plain[0, 0]
    assert adj[1, 1] > plain[1, 1]
    assert grid_outcomes(adj)["p_draw"] > grid_outcomes(plain)["p_draw"]


def test_fit_rho_recovers_sign_on_synthetic_data():
    rng = np.random.default_rng(7)
    n = 20000
    lam_h = rng.uniform(0.7, 2.2, n)
    lam_a = rng.uniform(0.7, 2.2, n)
    true_rho = -0.12
    gh = np.empty(n, dtype=int)
    ga = np.empty(n, dtype=int)
    goals = np.arange(11)
    for i in range(n):
        grid = score_grid(lam_h[i], lam_a[i], true_rho)
        flat = rng.choice(121, p=grid.ravel())
        gh[i], ga[i] = divmod(flat, 11)
    est = fit_rho(lam_h, lam_a, gh, ga)
    assert est == pytest.approx(true_rho, abs=0.04)
    # And fitting on rho=0 data stays near zero.
    for i in range(n):
        grid = score_grid(lam_h[i], lam_a[i], 0.0)
        flat = rng.choice(121, p=grid.ravel())
        gh[i], ga[i] = divmod(flat, 11)
    assert fit_rho(lam_h, lam_a, gh, ga) == pytest.approx(0.0, abs=0.04)


def test_tau_outside_low_cells_is_one():
    assert tau(np.array([3]), np.array([2]), 1.5, 1.2, -0.1)[0] == 1.0


def test_vectorized_grids_match_scalar():
    lh = np.array([1.4, 2.1])
    la = np.array([1.1, 0.6])
    grids = score_grids(lh, la, rho=-0.08)
    for i in range(2):
        np.testing.assert_allclose(grids[i], score_grid(lh[i], la[i], -0.08), rtol=1e-10)


def test_grid_outcomes_consistency():
    grid = score_grid(1.8, 0.9, -0.05)
    out = grid_outcomes(grid)
    assert out["p_home"] + out["p_draw"] + out["p_away"] == pytest.approx(1.0)
    assert out["p_home"] > out["p_away"]  # higher lambda side favoured
    probs = hda_probs(grid[None, :, :])
    np.testing.assert_allclose(
        probs[0], [out["p_home"], out["p_draw"], out["p_away"]], rtol=1e-12
    )
