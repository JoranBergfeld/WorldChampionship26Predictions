"""Load the winning Milestone 2 grid configuration from results/grid.csv."""

from __future__ import annotations

import pandas as pd

from src.experiments import GRID_CSV


def best_config(grid_csv=GRID_CSV) -> dict:
    df = pd.read_csv(grid_csv).drop_duplicates("config_id")
    r = df.sort_values("mean_rps").iloc[0]
    return {
        "config_id": r["config_id"],
        "elo": {
            "k_base": float(r["k_base"]),
            "regress_per_year": float(r["regress_per_year"]),
            "margin_mult": bool(r["margin_mult"]),
        },
        "window": f"{int(r['window'])}-01-01",
        "friendly_weight": float(r["friendly_weight"]),
        "feature_set": r["feature_set"],
        "lgb": {
            "num_leaves": int(r["num_leaves"]),
            "learning_rate": float(r["learning_rate"]),
            "min_child_samples": int(r["min_child_samples"]),
        },
        "mean_rps": float(r["mean_rps"]),
    }
