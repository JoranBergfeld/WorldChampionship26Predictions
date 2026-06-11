"""Sequential Elo engine for international football.

All hyperparameters are constructor arguments so the experiment grid can
sweep them. ``run`` returns **pre-match** ratings for every match: the
rating row for match *m* reflects only matches played strictly before *m*
(leak-free by construction).

Margin multiplier follows eloratings.net: x1 for a goal difference of 0
or 1, x1.5 for 2, (11 + gd) / 8 for 3 or more.
"""

from __future__ import annotations

from collections import defaultdict

import numpy as np
import pandas as pd


class Elo:
    def __init__(
        self,
        k_base: float = 32.0,
        home_adv: float = 80.0,
        margin_mult: bool = True,
        regress_per_year: float = 0.0,
        initial: float = 1500.0,
        friendly_k_factor: float = 0.5,
    ):
        self.k_base = k_base
        self.home_adv = home_adv
        self.margin_mult = margin_mult
        self.regress_per_year = regress_per_year
        self.initial = initial
        self.friendly_k_factor = friendly_k_factor

    def config_key(self) -> str:
        """Stable identifier for caching Elo passes per config."""
        return (
            f"k{self.k_base}_h{self.home_adv}_m{int(self.margin_mult)}"
            f"_r{self.regress_per_year}_i{self.initial}_f{self.friendly_k_factor}"
        )

    def _margin(self, goal_diff: int) -> float:
        if not self.margin_mult or goal_diff <= 1:
            return 1.0
        if goal_diff == 2:
            return 1.5
        return (11.0 + goal_diff) / 8.0

    def run(self, df: pd.DataFrame) -> pd.DataFrame:
        """Compute pre-match ratings for a chronological match frame.

        Expects columns: match_id, date, home_team, away_team, home_score,
        away_score, neutral, is_friendly. Returns a frame with match_id,
        elo_home, elo_away (ratings *before* the match result is applied).
        """
        ratings: dict[str, float] = defaultdict(lambda: self.initial)
        self.final_ratings_: dict[str, float] = ratings  # post-run snapshot
        out_home = np.empty(len(df))
        out_away = np.empty(len(df))
        current_year: int | None = None

        cols = df[
            ["home_team", "away_team", "home_score", "away_score", "neutral", "is_friendly"]
        ].to_numpy()
        years = df["date"].dt.year.to_numpy()

        for i, (home, away, hs, as_, neutral, friendly) in enumerate(cols):
            year = years[i]
            if current_year is None:
                current_year = year
            elif year > current_year and self.regress_per_year > 0:
                shrink = (1.0 - self.regress_per_year) ** (year - current_year)
                for team in ratings:
                    ratings[team] = self.initial + (ratings[team] - self.initial) * shrink
                current_year = year
            elif year > current_year:
                current_year = year

            rh, ra = ratings[home], ratings[away]
            out_home[i], out_away[i] = rh, ra

            adv = 0.0 if neutral else self.home_adv
            expected = 1.0 / (1.0 + 10.0 ** (-((rh + adv - ra) / 400.0)))
            if hs > as_:
                score = 1.0
            elif hs < as_:
                score = 0.0
            else:
                score = 0.5
            k = self.k_base * self._margin(abs(int(hs) - int(as_)))
            if friendly:
                k *= self.friendly_k_factor
            delta = k * (score - expected)
            ratings[home] = rh + delta
            ratings[away] = ra - delta

        return pd.DataFrame(
            {"match_id": df["match_id"].to_numpy(), "elo_home": out_home, "elo_away": out_away}
        )
