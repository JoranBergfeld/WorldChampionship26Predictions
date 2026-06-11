"""Load the martj42 international results dataset.

Conventions:
- Matches are sorted by date (stable sort), then assigned an integer
  ``match_id`` equal to their position. All downstream modules key on it.
- ``is_friendly`` is True iff tournament == "Friendly". Everything else
  counts as competitive for training/evaluation purposes.
- Rows with missing scores are unplayed fixtures; ``load_results`` drops
  them, ``load_fixtures`` returns them (used by the tournament simulator).
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
RESULTS_CSV = DATA_DIR / "results.csv"
SHOOTOUTS_CSV = DATA_DIR / "shootouts.csv"

RESULTS_URL = "https://raw.githubusercontent.com/martj42/international_results/master/results.csv"
SHOOTOUTS_URL = "https://raw.githubusercontent.com/martj42/international_results/master/shootouts.csv"
GOALSCORERS_URL = "https://raw.githubusercontent.com/martj42/international_results/master/goalscorers.csv"


def _load_raw(path: str | Path = RESULTS_CSV) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date", kind="stable").reset_index(drop=True)
    df["match_id"] = df.index
    df["neutral"] = df["neutral"].astype(bool)
    df["is_friendly"] = df["tournament"] == "Friendly"
    return df


def load_results(path: str | Path = RESULTS_CSV) -> pd.DataFrame:
    """Played matches only, chronological, with match_id."""
    df = _load_raw(path)
    df = df[df["home_score"].notna() & df["away_score"].notna()].copy()
    df["home_score"] = df["home_score"].astype(int)
    df["away_score"] = df["away_score"].astype(int)
    return df


def load_fixtures(path: str | Path = RESULTS_CSV) -> pd.DataFrame:
    """Unplayed fixtures (NaN scores), chronological."""
    df = _load_raw(path)
    return df[df["home_score"].isna() | df["away_score"].isna()].copy()


def load_shootouts(path: str | Path = SHOOTOUTS_CSV) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["date"] = pd.to_datetime(df["date"])
    return df


def refresh(data_dir: str | Path = DATA_DIR) -> None:
    """Re-download the dataset (it updates during tournaments)."""
    import requests

    data_dir = Path(data_dir)
    for url, name in [
        (RESULTS_URL, "results.csv"),
        (SHOOTOUTS_URL, "shootouts.csv"),
        (GOALSCORERS_URL, "goalscorers.csv"),
    ]:
        resp = requests.get(url, timeout=60)
        resp.raise_for_status()
        (data_dir / name).write_bytes(resp.content)
