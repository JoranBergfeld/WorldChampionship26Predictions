"""Rolling-origin validation folds by tournament.

Train on everything before the cutoff; test on the named tournament
editions (competitive matches only by construction — friendlies have
their own tournament label).
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

DEFAULT_TRAIN_START = "1970-01-01"


@dataclass(frozen=True)
class Fold:
    name: str
    train_cutoff: str  # exclusive
    tournaments: tuple[str, ...]
    test_year: int

    def train_mask(self, df: pd.DataFrame, train_start: str = DEFAULT_TRAIN_START) -> pd.Series:
        return (df["date"] >= train_start) & (df["date"] < self.train_cutoff)

    def test_mask(self, df: pd.DataFrame) -> pd.Series:
        return df["tournament"].isin(self.tournaments) & (df["date"].dt.year == self.test_year)


FOLDS = [
    Fold("wc2018", "2018-06-14", ("FIFA World Cup",), 2018),
    Fold("euro_copa_2021", "2021-06-01", ("UEFA Euro", "Copa América"), 2021),
    Fold("wc2022", "2022-11-01", ("FIFA World Cup",), 2022),
    Fold("euro_copa_2024", "2024-06-01", ("UEFA Euro", "Copa América"), 2024),
]
