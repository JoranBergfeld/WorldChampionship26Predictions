"""WC 2026 Monte Carlo tournament simulator (Milestone 3).

Run:  python -m src.simulate [--refresh] [--runs 10000] [--seed 26]

--refresh re-downloads data/results.csv + shootouts.csv (the dataset
updates during the tournament), then everything is recomputed: the best
grid config is retrained on all played matches through yesterday
(ongoing season weighted x2, see results/REPORT.md addendum), unplayed
fixtures are re-predicted, and results/forecast.md is regenerated.
Idempotent: played matches enter as fixed results, only unplayed
fixtures are sampled, fixed RNG seed.

Modeling approximations (documented):
- Features for future matches are frozen at "now": current Elo, form
  over the last 5 played matches; rest_days set to 4.0 (tournament
  rhythm); knockout venues treated as neutral.
- Group tiebreak: points, GD, GF, then random (FIFA's head-to-head and
  fair-play steps between GF and lots are skipped).
- Third-place slot assignment solves FIFA's slot constraints by
  backtracking (exact 495-row regulation table not machine-readable).
- Knockout draws: drawn grid cell -> winner decided by a shootout
  logistic P(home wins) fit on data/shootouts.csv vs Elo diff.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from src.best_config import best_config
from src.confederations import CONFED_CODE, CONFEDERATIONS, add_confederation_features
from src.data import load_fixtures, load_results, refresh
from src.dixon_coles import fit_rho, score_grid
from src.elo import Elo
from src.experiments import _CONFED_FEATS, FEATURE_SETS, RHO_WINDOW
from src.features import build_features
from src.metrics import EPS
from src.model import GoalsModel
from src.recency import RECENCY_WINDOW_DAYS
from src.wc2026 import FINAL, GROUPS, QF, R16, R32, SF, allocate_thirds

FORECAST_MD = Path(__file__).resolve().parent.parent / "results" / "forecast.md"
RECENCY_W = 2.0  # validated in results/REPORT.md addendum (at worst neutral)
KO_REST_DAYS = 4.0
MAX_G = 10

TEAM_TO_GROUP = {t: g for g, teams in GROUPS.items() for t in teams}
ROUND_LABELS = ["R32", "R16", "QF", "SF", "F", "champion"]


# --------------------------------------------------------------------------
# Model fitting and the frozen pairing predictor


def train_artifacts(asof: pd.Timestamp):
    """Train best config on everything before `asof`; return predictor parts."""
    cfg = best_config()
    results = load_results()
    results = results[results["date"] < asof]
    elo = Elo(**cfg["elo"])
    ratings = elo.run(results)
    feats = add_confederation_features(build_features(results, elo_ratings=ratings))

    features = FEATURE_SETS[cfg["feature_set"]]
    cats = [f for f in _CONFED_FEATS if f in features]
    train = feats[feats["date"] >= cfg["window"]]
    recent = (asof - train["date"]).dt.days <= RECENCY_WINDOW_DAYS
    model = GoalsModel(
        lgb_params=cfg["lgb"], friendly_weight=cfg["friendly_weight"],
        features=features, categorical_features=cats,
    ).fit(train, weight_mult=np.where(recent, RECENCY_W, 1.0))

    comp = results[~results["is_friendly"]].tail(RHO_WINDOW)
    lam = model.predict_match_lambdas(feats[feats["match_id"].isin(comp["match_id"])]).merge(
        comp[["match_id", "home_score", "away_score"]], on="match_id"
    )
    rho = fit_rho(lam["lam_home"], lam["lam_away"], lam["home_score"], lam["away_score"])

    snapshot = team_snapshot(feats, dict(elo.final_ratings_), asof)
    shootout = fit_shootout_model(results, ratings)
    return cfg, model, rho, snapshot, shootout


def team_snapshot(feats: pd.DataFrame, final_elo: dict[str, float],
                  asof: pd.Timestamp) -> pd.DataFrame:
    """Per-team frozen features as of `asof` (current Elo, last-5 form)."""
    rows = []
    for team, g in feats.groupby("team", sort=False):
        last5 = g.tail(5)
        pts = np.where(last5["goals"] > last5["goals_against"], 3.0,
                       np.where(last5["goals"] == last5["goals_against"], 1.0, 0.0))
        rows.append(
            {
                "team": team,
                "elo": final_elo.get(team, 1500.0),
                "form_pts5": float(pts.mean()),
                "gs5": float(last5["goals"].mean()),
                "gc5": float(last5["goals_against"].mean()),
                "confed": CONFED_CODE[CONFEDERATIONS[team]],
            }
        )
    return pd.DataFrame(rows).set_index("team")


class PairingPredictor:
    """DC score grid for an arbitrary pairing, from frozen team snapshots."""

    def __init__(self, model: GoalsModel, rho: float, snapshot: pd.DataFrame):
        self.model = model
        self.rho = rho
        self.snap = snapshot
        self._cache: dict[tuple[str, str, bool], np.ndarray] = {}

    def _row(self, team: str, opp: str, is_home: int, neutral: int) -> dict:
        t, o = self.snap.loc[team], self.snap.loc[opp]
        return {
            "is_home": is_home, "neutral": neutral, "is_friendly": 0,
            "team_elo": t["elo"], "opp_elo": o["elo"], "elo_diff": t["elo"] - o["elo"],
            "team_form_pts5": t["form_pts5"], "opp_form_pts5": o["form_pts5"],
            "team_gs5": t["gs5"], "team_gc5": t["gc5"],
            "opp_gs5": o["gs5"], "opp_gc5": o["gc5"],
            "team_rest_days": KO_REST_DAYS, "opp_rest_days": KO_REST_DAYS,
            "team_confed": t["confed"], "opp_confed": o["confed"],
            "confed_matchup": int(t["confed"]) * 7 + int(o["confed"]),
        }

    def grid(self, home: str, away: str, neutral: bool = True) -> np.ndarray:
        key = (home, away, neutral)
        if key not in self._cache:
            n = int(neutral)
            df = pd.DataFrame([
                self._row(home, away, is_home=0 if neutral else 1, neutral=n),
                self._row(away, home, is_home=0, neutral=n),
            ])
            lam = self.model.predict_long(df)
            self._cache[key] = score_grid(lam[0], lam[1], self.rho, MAX_G)
        return self._cache[key]

    def elo_diff(self, home: str, away: str) -> float:
        return float(self.snap.loc[home, "elo"] - self.snap.loc[away, "elo"])


def fit_shootout_model(results: pd.DataFrame, ratings: pd.DataFrame):
    """P(home side wins a shootout) ~ logistic(elo_diff). Fit on shootouts.csv."""
    from src.data import load_shootouts

    so = load_shootouts().merge(
        results[["date", "home_team", "away_team", "match_id"]],
        on=["date", "home_team", "away_team"], how="inner",
    ).merge(ratings, on="match_id")
    x = ((so["elo_home"] - so["elo_away"]) / 400.0).to_numpy()
    y = (so["winner"] == so["home_team"]).to_numpy().astype(float)

    def nll(w):
        p = 1.0 / (1.0 + np.exp(-(w[0] + w[1] * x)))
        p = np.clip(p, EPS, 1 - EPS)
        return float(-(y * np.log(p) + (1 - y) * np.log(1 - p)).mean())

    w = minimize(nll, np.zeros(2), method="L-BFGS-B").x

    def p_home_wins(elo_diff: float) -> float:
        return float(1.0 / (1.0 + np.exp(-(w[0] + w[1] * elo_diff / 400.0))))

    return p_home_wins


# --------------------------------------------------------------------------
# Monte Carlo


def simulate(predictor: PairingPredictor, shootout, fixtures: pd.DataFrame,
             played: pd.DataFrame, runs: int, seed: int):
    """Returns (advancement counts, final pairing counter, group-win counts)."""
    rng = np.random.default_rng(seed)

    fx = fixtures[fixtures["tournament"] == "FIFA World Cup"].copy()
    fx_list = list(fx[["home_team", "away_team", "neutral"]].itertuples(index=False))
    # Pre-sample all unplayed group matches for all runs at once.
    sampled = np.empty((runs, len(fx_list), 2), dtype=np.int64)
    for j, (h, a, neutral) in enumerate(fx_list):
        flat = predictor.grid(h, a, bool(neutral)).ravel()
        draws = rng.choice(len(flat), size=runs, p=flat / flat.sum())
        sampled[:, j, 0], sampled[:, j, 1] = np.divmod(draws, MAX_G + 1)

    fixed = [
        (r.home_team, r.away_team, int(r.home_score), int(r.away_score))
        for r in played.itertuples(index=False)
    ]

    reach = defaultdict(lambda: np.zeros(len(ROUND_LABELS), dtype=np.int64))
    group_wins = Counter()
    finals = Counter()

    def ko_winner(home: str, away: str) -> str:
        g = predictor.grid(home, away, neutral=True)
        p_h = np.tril(g, -1).sum()
        p_d = np.trace(g)
        u = rng.uniform()
        if u < p_h:
            return home
        if u < p_h + p_d:
            return home if rng.uniform() < shootout(predictor.elo_diff(home, away)) else away
        return away

    for run in range(runs):
        # --- group stage
        stats = {t: [0, 0, 0] for t in TEAM_TO_GROUP}  # pts, gd, gf
        def book(h, a, hs, as_):
            stats[h][1] += hs - as_; stats[h][2] += hs
            stats[a][1] += as_ - hs; stats[a][2] += as_
            if hs > as_:
                stats[h][0] += 3
            elif hs < as_:
                stats[a][0] += 3
            else:
                stats[h][0] += 1; stats[a][0] += 1
        for h, a, hs, as_ in fixed:
            book(h, a, hs, as_)
        for j, (h, a, _) in enumerate(fx_list):
            book(h, a, int(sampled[run, j, 0]), int(sampled[run, j, 1]))

        slot_team: dict[str, str] = {}
        thirds: list[tuple[tuple, str]] = []
        for letter, teams in GROUPS.items():
            order = sorted(teams, key=lambda t: (*stats[t], rng.uniform()), reverse=True)
            slot_team[f"1{letter}"] = order[0]
            slot_team[f"2{letter}"] = order[1]
            thirds.append((tuple(stats[order[2]]) + (rng.uniform(),), letter))
            group_wins[order[0]] += 1
        thirds.sort(reverse=True)
        qualified = [letter for _, letter in thirds[:8]]
        alloc = allocate_thirds(qualified)
        for match, letter in alloc.items():
            third_team = next(
                t for t in GROUPS[letter]
                if t not in (slot_team[f"1{letter}"], slot_team[f"2{letter}"])
            )
            slot_team[f"third_{match}"] = third_team

        # --- knockout
        winners: dict[int, str] = {}
        participants: dict[int, tuple[str, str]] = {}
        for m, (a, b) in R32.items():
            ta = slot_team[a] if not a.startswith("3:") else slot_team[f"third_{m}"]
            tb = slot_team[b] if not b.startswith("3:") else slot_team[f"third_{m}"]
            participants[m] = (ta, tb)
        for stage, mapping in (("R32", None), ("R16", R16), ("QF", QF), ("SF", SF)):
            if mapping is not None:
                participants = {
                    m: (winners[x], winners[y]) for m, (x, y) in mapping.items()
                }
            idx = ROUND_LABELS.index(stage)
            for m, (ta, tb) in participants.items():
                reach[ta][idx] += 1
                reach[tb][idx] += 1
                winners[m] = ko_winner(ta, tb)
        f1, f2 = winners[FINAL[0]], winners[FINAL[1]]
        reach[f1][ROUND_LABELS.index("F")] += 1
        reach[f2][ROUND_LABELS.index("F")] += 1
        finals[tuple(sorted((f1, f2)))] += 1
        champ = ko_winner(f1, f2)
        reach[champ][ROUND_LABELS.index("champion")] += 1

    return reach, finals, group_wins


# --------------------------------------------------------------------------
# Forecast output


def write_forecast(predictor: PairingPredictor, fixtures: pd.DataFrame,
                   played: pd.DataFrame, reach, finals, group_wins,
                   runs: int, cfg: dict, asof: pd.Timestamp) -> None:
    from src.dixon_coles import grid_outcomes

    lines = [
        "# World Cup 2026 forecast",
        "",
        f"Generated {asof.date()} from {runs:,} Monte Carlo tournament runs.",
        f"Model: best grid config `{cfg['config_id']}` retrained on all matches "
        f"through {asof.date()} (ongoing season weight x{RECENCY_W}). "
        f"{len(played)} group match(es) already played are fixed; "
        "see src/simulate.py docstring for modeling approximations.",
        "",
        "## Title and advancement probabilities (%)",
        "",
        "| team | win group | R32 | R16 | QF | SF | final | champion |",
        "|---|---|---|---|---|---|---|---|",
    ]
    table = []
    for team in TEAM_TO_GROUP:
        r = reach[team]
        table.append(
            (
                team,
                group_wins[team] / runs * 100,
                r[ROUND_LABELS.index("R32")] / runs * 100,
                r[ROUND_LABELS.index("R16")] / runs * 100,
                r[ROUND_LABELS.index("QF")] / runs * 100,
                r[ROUND_LABELS.index("SF")] / runs * 100,
                r[ROUND_LABELS.index("F")] / runs * 100,
                r[ROUND_LABELS.index("champion")] / runs * 100,
            )
        )
    table.sort(key=lambda x: -x[7])
    for t in table:
        lines.append(
            f"| {t[0]} ({TEAM_TO_GROUP[t[0]]}) | {t[1]:.1f} | {t[2]:.1f} | {t[3]:.1f} "
            f"| {t[4]:.1f} | {t[5]:.1f} | {t[6]:.1f} | **{t[7]:.1f}** |"
        )

    lines += ["", "## Ten most likely finals", "",
              "| final | probability |", "|---|---|"]
    for (a, b), n in finals.most_common(10):
        lines.append(f"| {a} vs {b} | {n / runs * 100:.1f}% |")

    lines += ["", "## Fixture predictions (unplayed, by matchday)", ""]
    fx = fixtures[fixtures["tournament"] == "FIFA World Cup"].sort_values(["date", "match_id"])
    current_day = None
    for r in fx.itertuples(index=False):
        if r.date != current_day:
            current_day = r.date
            lines += [f"### {pd.Timestamp(r.date).date()}", "",
                      "| match | most likely | P(H) | P(D) | P(A) |", "|---|---|---|---|---|"]
        out = grid_outcomes(predictor.grid(r.home_team, r.away_team, bool(r.neutral)))
        hs, as_ = out["top_score"]
        lines.append(
            f"| {r.home_team} vs {r.away_team} | {hs}-{as_} | {out['p_home']:.2f} "
            f"| {out['p_draw']:.2f} | {out['p_away']:.2f} |"
        )
    FORECAST_MD.parent.mkdir(exist_ok=True)
    FORECAST_MD.write_text("\n".join(lines) + "\n")
    print(f"wrote {FORECAST_MD}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--refresh", action="store_true", help="re-download dataset first")
    ap.add_argument("--runs", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=26)
    args = ap.parse_args()

    if args.refresh:
        print("refreshing data...")
        refresh()

    asof = pd.Timestamp.today().normalize()  # train strictly before today
    cfg, model, rho, snapshot, shootout = train_artifacts(asof)
    print(f"trained {cfg['config_id']} (rho={rho:.3f}) on matches < {asof.date()}")

    predictor = PairingPredictor(model, rho, snapshot)
    fixtures = load_fixtures()
    results = load_results()
    played = results[(results["tournament"] == "FIFA World Cup")
                     & (results["date"] >= "2026-06-01")]

    reach, finals, group_wins = simulate(predictor, shootout, fixtures, played,
                                         args.runs, args.seed)
    write_forecast(predictor, fixtures, played, reach, finals, group_wins,
                   args.runs, cfg, asof)


if __name__ == "__main__":
    main()
