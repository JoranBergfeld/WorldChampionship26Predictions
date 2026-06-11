"""Dixon-Coles adjusted Poisson score grid.

Independent Poisson over 0..max_goals per side, with the Dixon-Coles
``tau`` correction applied to the four low-score cells {0,1}x{0,1} to fix
the empirical excess of draws/low scores, then renormalized.

rho is fit by maximum likelihood (scipy bounded scalar minimization) on
observed scores given model-predicted lambdas — per spec, on the most
recent 4,000 competitive matches of each training fold.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.stats import poisson

from src.metrics import EPS

MAX_GOALS = 10
RHO_BOUNDS = (-0.9, 0.9)


def tau(x: np.ndarray, y: np.ndarray, lam_h: np.ndarray, lam_a: np.ndarray,
        rho: float) -> np.ndarray:
    """Dixon-Coles correction factor; 1.0 outside the {0,1}x{0,1} cells."""
    x = np.asarray(x)
    y = np.asarray(y)
    out = np.ones(np.broadcast(x, y).shape)
    out = np.where((x == 0) & (y == 0), 1.0 - lam_h * lam_a * rho, out)
    out = np.where((x == 0) & (y == 1), 1.0 + lam_h * rho, out)
    out = np.where((x == 1) & (y == 0), 1.0 + lam_a * rho, out)
    out = np.where((x == 1) & (y == 1), 1.0 - rho, out)
    return out


def fit_rho(lam_h: np.ndarray, lam_a: np.ndarray, goals_h: np.ndarray,
            goals_a: np.ndarray) -> float:
    """MLE for rho given per-match lambdas and observed goals."""
    lam_h = np.asarray(lam_h, dtype=float)
    lam_a = np.asarray(lam_a, dtype=float)
    gh = np.asarray(goals_h)
    ga = np.asarray(goals_a)
    base = poisson.logpmf(gh, lam_h) + poisson.logpmf(ga, lam_a)

    def nll(rho: float) -> float:
        t = tau(gh, ga, lam_h, lam_a, rho)
        return float(-(base + np.log(np.clip(t, EPS, None))).sum())

    res = minimize_scalar(nll, bounds=RHO_BOUNDS, method="bounded")
    return float(res.x)


def score_grid(lam_h: float, lam_a: float, rho: float = 0.0,
               max_goals: int = MAX_GOALS) -> np.ndarray:
    """(max_goals+1, max_goals+1) matrix of P(home=i, away=j), renormalized."""
    goals = np.arange(max_goals + 1)
    ph = poisson.pmf(goals, lam_h)
    pa = poisson.pmf(goals, lam_a)
    grid = np.outer(ph, pa)
    if rho != 0.0:
        ii, jj = np.meshgrid(goals[:2], goals[:2], indexing="ij")
        grid[:2, :2] *= tau(ii, jj, lam_h, lam_a, rho)
    grid = np.clip(grid, 0.0, None)
    return grid / grid.sum()


def score_grids(lam_h: np.ndarray, lam_a: np.ndarray, rho: float = 0.0,
                max_goals: int = MAX_GOALS) -> np.ndarray:
    """Vectorized grids: (n, max_goals+1, max_goals+1)."""
    lam_h = np.asarray(lam_h, dtype=float)[:, None]
    lam_a = np.asarray(lam_a, dtype=float)[:, None]
    goals = np.arange(max_goals + 1)[None, :]
    ph = poisson.pmf(goals, lam_h)  # (n, G)
    pa = poisson.pmf(goals, lam_a)
    grids = ph[:, :, None] * pa[:, None, :]
    if rho != 0.0:
        lh = lam_h[:, 0]
        la = lam_a[:, 0]
        grids[:, 0, 0] *= 1.0 - lh * la * rho
        grids[:, 0, 1] *= 1.0 + lh * rho
        grids[:, 1, 0] *= 1.0 + la * rho
        grids[:, 1, 1] *= 1.0 - rho
    grids = np.clip(grids, 0.0, None)
    return grids / grids.sum(axis=(1, 2), keepdims=True)


def grid_outcomes(grid: np.ndarray) -> dict:
    """Derived quantities from one score grid."""
    p_home = float(np.tril(grid, -1).sum())  # i > j
    p_draw = float(np.trace(grid))
    p_away = float(np.triu(grid, 1).sum())
    idx = np.unravel_index(np.argmax(grid), grid.shape)
    goals = np.arange(grid.shape[0])
    total = goals[:, None] + goals[None, :]
    p_over25 = float(grid[total >= 3].sum())
    return {
        "p_home": p_home,
        "p_draw": p_draw,
        "p_away": p_away,
        "top_score": (int(idx[0]), int(idx[1])),
        "p_over25": p_over25,
    }


def hda_probs(grids: np.ndarray) -> np.ndarray:
    """(n, 3) [H, D, A] probabilities from (n, G, G) grids."""
    g = grids.shape[1]
    lower = np.tril(np.ones((g, g)), -1)
    eye = np.eye(g)
    upper = np.triu(np.ones((g, g)), 1)
    return np.stack(
        [
            (grids * lower).sum(axis=(1, 2)),
            (grids * eye).sum(axis=(1, 2)),
            (grids * upper).sum(axis=(1, 2)),
        ],
        axis=1,
    )
