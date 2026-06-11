"""Multinomial logistic baseline: P(H/D/A) from Elo difference + venue.

This stands in for the original repo's logistic baseline (the regression
gate RPS <= 0.1776 was quoted from it). Fit with scipy L-BFGS; the away
class is the softmax reference. Match-level (not long-format).
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize

from src.metrics import EPS


def _design(elo_diff: np.ndarray, neutral: np.ndarray) -> np.ndarray:
    # elo_diff = elo_home - elo_away; scale to keep L-BFGS well conditioned.
    return np.column_stack(
        [np.ones(len(elo_diff)), np.asarray(elo_diff) / 400.0, 1.0 - np.asarray(neutral, dtype=float)]
    )


class LogisticBaseline:
    """3-class softmax regression on [1, elo_diff/400, is_home_venue]."""

    def __init__(self):
        self.weights: np.ndarray | None = None  # shape (2, n_features); A is reference

    @staticmethod
    def _probs(weights: np.ndarray, x: np.ndarray) -> np.ndarray:
        logits = np.column_stack([x @ weights[0], x @ weights[1], np.zeros(len(x))])
        logits -= logits.max(axis=1, keepdims=True)
        e = np.exp(logits)
        return e / e.sum(axis=1, keepdims=True)

    def fit(self, elo_diff: np.ndarray, neutral: np.ndarray, outcomes: np.ndarray,
            sample_weight: np.ndarray | None = None) -> "LogisticBaseline":
        x = _design(elo_diff, neutral)
        y = np.asarray(outcomes)
        w = np.ones(len(y)) if sample_weight is None else np.asarray(sample_weight, dtype=float)
        k = x.shape[1]

        def nll(flat: np.ndarray) -> float:
            p = self._probs(flat.reshape(2, k), x)
            return float(-(w * np.log(np.clip(p[np.arange(len(y)), y], EPS, 1.0))).sum() / w.sum())

        res = minimize(nll, np.zeros(2 * k), method="L-BFGS-B")
        self.weights = res.x.reshape(2, k)
        return self

    def predict_proba(self, elo_diff: np.ndarray, neutral: np.ndarray) -> np.ndarray:
        """Returns (n, 3) probabilities ordered [H, D, A]."""
        if self.weights is None:
            raise RuntimeError("fit first")
        return self._probs(self.weights, _design(elo_diff, neutral))
