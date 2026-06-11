"""Evaluation metrics.

Outcome probability vectors are always ordered ``[H, D, A]``. The ordinal
structure used by RPS is A < D < H (equivalently H < D < A — RPS is
symmetric under reversal), so cumulative sums run across that ordering.

``outcome`` integers: 0 = home win, 1 = draw, 2 = away win.
"""

from __future__ import annotations

import numpy as np

EPS = 1e-15


def outcome_index(home_goals: np.ndarray, away_goals: np.ndarray) -> np.ndarray:
    """0=H, 1=D, 2=A."""
    return np.where(home_goals > away_goals, 0, np.where(home_goals == away_goals, 1, 2))


def rps(probs: np.ndarray, outcomes: np.ndarray) -> float:
    """Mean ranked probability score for 3-way ordered outcomes.

    probs: (n, 3) array ordered [H, D, A]; outcomes: (n,) ints 0/1/2.
    """
    probs = np.asarray(probs, dtype=float)
    onehot = np.eye(3)[np.asarray(outcomes)]
    cum_diff = np.cumsum(probs, axis=1) - np.cumsum(onehot, axis=1)
    return float(np.mean(np.sum(cum_diff**2, axis=1) / 2.0))


def log_loss(probs: np.ndarray, outcomes: np.ndarray) -> float:
    probs = np.clip(np.asarray(probs, dtype=float), EPS, 1.0)
    return float(-np.mean(np.log(probs[np.arange(len(outcomes)), np.asarray(outcomes)])))


def scoreline_log_likelihood(grids: np.ndarray, home_goals: np.ndarray,
                             away_goals: np.ndarray) -> float:
    """Mean log probability of the observed exact score.

    grids: (n, G, G) array of score probabilities; goals clipped to grid size.
    """
    grids = np.asarray(grids, dtype=float)
    g = grids.shape[1] - 1
    h = np.clip(np.asarray(home_goals), 0, g)
    a = np.clip(np.asarray(away_goals), 0, g)
    p = grids[np.arange(len(h)), h, a]
    return float(np.mean(np.log(np.clip(p, EPS, 1.0))))


def calibration_table(probs: np.ndarray, hit: np.ndarray, n_bins: int = 10) -> list[dict]:
    """Bin predicted probability of an event vs. its empirical frequency."""
    probs = np.asarray(probs, dtype=float)
    hit = np.asarray(hit, dtype=float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    rows = []
    idx = np.clip(np.digitize(probs, edges) - 1, 0, n_bins - 1)
    for b in range(n_bins):
        mask = idx == b
        if mask.sum() == 0:
            continue
        rows.append(
            {
                "bin_low": float(edges[b]),
                "bin_high": float(edges[b + 1]),
                "n": int(mask.sum()),
                "mean_predicted": float(probs[mask].mean()),
                "observed_rate": float(hit[mask].mean()),
            }
        )
    return rows
