"""Derived golden-boot estimate (NOT a player model).

The pipeline is team-level. This module estimates player tournament goals
as: expected team tournament goals (Monte Carlo with sampled knockout
scorelines) x the player's share of his national team's goals over the
last two years (data/goalscorers.csv, own goals excluded).

Known artifacts (see README): shares from small samples are noisy, no
squad/injury/retirement awareness. Run: python -m src.scorers
"""

from __future__ import annotations

from collections import Counter

import numpy as np
import pandas as pd

from src.data import DATA_DIR, load_fixtures
from src.simulate import GROUPS, TEAM_TO_GROUP, PairingPredictor, train_artifacts
from src.wc2026 import FINAL, QF, R16, R32, SF, allocate_thirds

SHARE_WINDOW_START = "2024-06-01"
MAX_G = 10


def expected_team_goals(predictor: PairingPredictor, shootout, runs: int = 3000,
                        seed: int = 26) -> dict[str, float]:
    rng = np.random.default_rng(seed)
    fx = load_fixtures()
    fx_list = list(
        fx[fx["tournament"] == "FIFA World Cup"][["home_team", "away_team", "neutral"]]
        .itertuples(index=False)
    )
    sampled = np.empty((runs, len(fx_list), 2), dtype=np.int64)
    for j, (h, a, n) in enumerate(fx_list):
        flat = predictor.grid(h, a, bool(n)).ravel()
        d = rng.choice(len(flat), size=runs, p=flat / flat.sum())
        sampled[:, j, 0], sampled[:, j, 1] = np.divmod(d, MAX_G + 1)

    goals = Counter()

    def sample_score(h: str, a: str) -> tuple[int, int]:
        flat = predictor.grid(h, a, True).ravel()
        return divmod(int(rng.choice(len(flat), p=flat / flat.sum())), MAX_G + 1)

    for run in range(runs):
        stats = {t: [0, 0, 0] for t in TEAM_TO_GROUP}
        for j, (h, a, _) in enumerate(fx_list):
            hs, as_ = int(sampled[run, j, 0]), int(sampled[run, j, 1])
            goals[h] += hs
            goals[a] += as_
            stats[h][1] += hs - as_; stats[h][2] += hs
            stats[a][1] += as_ - hs; stats[a][2] += as_
            if hs > as_:
                stats[h][0] += 3
            elif hs < as_:
                stats[a][0] += 3
            else:
                stats[h][0] += 1; stats[a][0] += 1
        slot, thirds = {}, []
        for letter, teams in GROUPS.items():
            order = sorted(teams, key=lambda t: (*stats[t], rng.uniform()), reverse=True)
            slot[f"1{letter}"], slot[f"2{letter}"], slot[f"3{letter}"] = order[:3]
            thirds.append((tuple(stats[order[2]]) + (rng.uniform(),), letter))
        thirds.sort(reverse=True)
        alloc = allocate_thirds([letter for _, letter in thirds[:8]])
        parts = {
            m: (
                slot[a] if not a.startswith("3:") else slot[f"3{alloc[m]}"],
                slot[b] if not b.startswith("3:") else slot[f"3{alloc[m]}"],
            )
            for m, (a, b) in R32.items()
        }
        winners: dict[int, str] = {}
        for mapping in (None, R16, QF, SF, {0: FINAL}):
            if mapping is not None:
                parts = {m: (winners[x], winners[y]) for m, (x, y) in mapping.items()}
            for m, (ta, tb) in parts.items():
                hs, as_ = sample_score(ta, tb)
                goals[ta] += hs
                goals[tb] += as_
                if hs > as_:
                    winners[m] = ta
                elif hs < as_:
                    winners[m] = tb
                else:
                    winners[m] = ta if rng.uniform() < shootout(
                        predictor.elo_diff(ta, tb)) else tb
    return {t: goals[t] / runs for t in TEAM_TO_GROUP}


def scorer_table(exp_goals: dict[str, float]) -> pd.DataFrame:
    gs = pd.read_csv(DATA_DIR / "goalscorers.csv", parse_dates=["date"])
    gs = gs[
        (gs["date"] >= SHARE_WINDOW_START)
        & (~gs["own_goal"].astype(bool))
        & gs["scorer"].notna()
        & gs["team"].isin(TEAM_TO_GROUP)
    ]
    rows = []
    for team, g in gs.groupby("team"):
        total = len(g)
        for scorer, n in g["scorer"].value_counts().items():
            rows.append(
                {
                    "player": scorer, "team": team, "nt_goals_2y": int(n),
                    "share": n / total, "team_exp_goals": exp_goals[team],
                    "exp_wc_goals": n / total * exp_goals[team],
                }
            )
    return pd.DataFrame(rows).sort_values("exp_wc_goals", ascending=False)


def main() -> None:
    asof = pd.Timestamp.today().normalize()
    cfg, model, rho, snapshot, shootout = train_artifacts(asof)
    predictor = PairingPredictor(model, rho, snapshot)
    exp = expected_team_goals(predictor, shootout)
    print(scorer_table(exp).head(12).to_string(index=False,
                                               float_format=lambda x: f"{x:.2f}"))


if __name__ == "__main__":
    main()
