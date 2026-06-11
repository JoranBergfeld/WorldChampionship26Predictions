"""Generate results/REPORT.md from results/grid.csv (Milestone 2)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.experiments import FEATURE_SETS, GRID_CSV, REPORT_MD

AXES = {
    "k_base": "Elo k_base",
    "regress_per_year": "Elo yearly regression",
    "margin_mult": "Elo margin multiplier",
    "window": "Training window start",
    "friendly_weight": "Friendly sample weight",
    "feature_set": "Feature set",
    "num_leaves": "LGB num_leaves",
    "learning_rate": "LGB learning_rate",
    "min_child_samples": "LGB min_child_samples",
}

_OTHER_AXES = [a for a in AXES if a != "feature_set"]


def _fmt(x: float, nd: int = 4) -> str:
    return f"{x:.{nd}f}"


def ablation_deltas(df: pd.DataFrame) -> pd.DataFrame:
    """Mean RPS change vs the elo-only arm, over configs matched on all other axes."""
    wide = df.pivot_table(index=_OTHER_AXES, columns="feature_set", values="mean_rps")
    wide = wide.dropna()
    rows = []
    for fs in FEATURE_SETS:
        if fs == "elo":
            continue
        delta = wide[fs] - wide["elo"]
        rows.append(
            {
                "feature_set": fs,
                "mean_delta_rps": float(delta.mean()),
                "median_delta_rps": float(delta.median()),
                "pct_configs_improved": float((delta < 0).mean() * 100),
                "n_matched": int(len(delta)),
            }
        )
    return pd.DataFrame(rows)


def confed_calibration(df: pd.DataFrame) -> pd.DataFrame:
    """Inter-confederation metrics: +confed arm vs its matched +rest arm."""
    wide_rps = df.pivot_table(index=_OTHER_AXES, columns="feature_set", values="intercon_rps").dropna()
    wide_dp = df.pivot_table(index=_OTHER_AXES, columns="feature_set", values="intercon_draw_pred").dropna()
    actual = df["intercon_draw_actual"].dropna().iloc[0]
    return pd.DataFrame(
        [
            {
                "arm": "elo_form_rest",
                "intercon_rps": float(wide_rps["elo_form_rest"].mean()),
                "intercon_draw_pred": float(wide_dp["elo_form_rest"].mean()),
                "intercon_draw_actual": float(actual),
            },
            {
                "arm": "elo_form_rest_confed",
                "intercon_rps": float(wide_rps["elo_form_rest_confed"].mean()),
                "intercon_draw_pred": float(wide_dp["elo_form_rest_confed"].mean()),
                "intercon_draw_actual": float(actual),
            },
        ]
    )


def gate_check(best: pd.Series) -> dict:
    """Re-run the regression gate (train < 2022, all competitive 2022+) with a grid config."""
    from src.confederations import add_confederation_features
    from src.data import load_results
    from src.dixon_coles import fit_rho, hda_probs, score_grids
    from src.experiments import (
        _CONFED_FEATS,
        FEATURE_SETS,
        RHO_WINDOW,
        cached_elo_ratings,
    )
    from src.features import build_features
    from src.metrics import outcome_index, rps
    from src.model import GoalsModel

    results = load_results()
    elo_cfg = {
        "k_base": float(best["k_base"]),
        "regress_per_year": float(best["regress_per_year"]),
        "margin_mult": bool(best["margin_mult"]),
    }
    feats = add_confederation_features(
        build_features(results, elo_ratings=cached_elo_ratings(results, elo_cfg))
    )
    window = f"{int(best['window'])}-01-01"
    features = FEATURE_SETS[best["feature_set"]]
    train = feats[(feats["date"] >= window) & (feats["date"] < "2022-01-01")]
    model = GoalsModel(
        lgb_params={
            "num_leaves": int(best["num_leaves"]),
            "learning_rate": float(best["learning_rate"]),
            "min_child_samples": int(best["min_child_samples"]),
        },
        friendly_weight=float(best["friendly_weight"]),
        features=features,
        categorical_features=[f for f in _CONFED_FEATS if f in features],
    ).fit(train)

    train_m = results[(results["date"] >= window) & (results["date"] < "2022-01-01")]
    test_m = results[(results["date"] >= "2022-01-01") & (~results["is_friendly"])]
    comp_recent = train_m[~train_m["is_friendly"]].tail(RHO_WINDOW)
    lam_rho = model.predict_match_lambdas(
        feats[feats["match_id"].isin(comp_recent["match_id"])]
    ).merge(comp_recent[["match_id", "home_score", "away_score"]], on="match_id")
    rho = fit_rho(lam_rho["lam_home"], lam_rho["lam_away"],
                  lam_rho["home_score"], lam_rho["away_score"])
    lam = model.predict_match_lambdas(feats[feats["match_id"].isin(test_m["match_id"])]).merge(
        test_m[["match_id", "home_score", "away_score"]], on="match_id"
    )
    probs = hda_probs(score_grids(lam["lam_home"], lam["lam_away"], rho))
    out = outcome_index(lam["home_score"].to_numpy(), lam["away_score"].to_numpy())
    return {
        "rps": rps(probs, out),
        "n": len(out),
        "draw_pred": float(probs[:, 1].mean()),
        "draw_actual": float((out == 1).mean()),
    }


def write_report(grid_csv=GRID_CSV, report_md=REPORT_MD) -> None:
    df = pd.read_csv(grid_csv)
    df = df.drop_duplicates(subset="config_id", keep="last")
    total = 7776
    lines = [
        "# Milestone 2 — Experiment grid report",
        "",
        f"Cells scored: **{len(df)}/{total}**. Metric: mean RPS across the four "
        "rolling-origin folds (WC2018, Euro2020+Copa2021, WC2022, Euro2024+Copa2024), "
        "competitive test matches only.",
        "",
        "## Best configuration",
        "",
    ]
    best = df.sort_values("mean_rps").iloc[0]
    lines += [
        f"- mean RPS **{_fmt(best['mean_rps'])}** (folds: wc2018 {_fmt(best['rps_wc2018'])}, "
        f"euro/copa21 {_fmt(best['rps_euro_copa_2021'])}, wc2022 {_fmt(best['rps_wc2022'])}, "
        f"euro/copa24 {_fmt(best['rps_euro_copa_2024'])})",
        f"- Elo: k_base={best['k_base']}, regress_per_year={best['regress_per_year']}, "
        f"margin_mult={best['margin_mult']}",
        f"- window start {best['window']}, friendly weight {best['friendly_weight']}, "
        f"features `{best['feature_set']}`",
        f"- LightGBM: num_leaves={best['num_leaves']}, lr={best['learning_rate']}, "
        f"min_child_samples={best['min_child_samples']}",
        f"- draws: predicted {_fmt(best['draw_pred'], 3)} vs actual {_fmt(best['draw_actual'], 3)}; "
        f"scoreline LL {_fmt(best['mean_scoreline_ll'])}",
        f"- config_id `{best['config_id']}`",
        "",
        "### Top 10 configurations",
        "",
        "| mean RPS | elo (k/regress/margin) | window | friendly_w | features | lgb (leaves/lr/mcs) |",
        "|---|---|---|---|---|---|",
    ]
    for _, r in df.sort_values("mean_rps").head(10).iterrows():
        lines.append(
            f"| {_fmt(r['mean_rps'])} | {r['k_base']}/{r['regress_per_year']}/"
            f"{'on' if r['margin_mult'] else 'off'} | {r['window']} | {r['friendly_weight']} "
            f"| {r['feature_set']} | {r['num_leaves']}/{r['learning_rate']}/{r['min_child_samples']} |"
        )

    lines += ["", "## Axis marginals (mean RPS per level, all else marginalized)", ""]
    for axis, label in AXES.items():
        marg = df.groupby(axis)["mean_rps"].agg(["mean", "min"]).sort_index()
        cells = ", ".join(f"{idx}: {_fmt(row['mean'])} (best {_fmt(row['min'])})"
                          for idx, row in marg.iterrows())
        lines.append(f"- **{label}** — {cells}")

    lines += ["", "## Feature ablation (delta mean RPS vs elo-only, matched configs)", ""]
    ab = ablation_deltas(df)
    lines += [
        "| arm | mean Δ RPS | median Δ RPS | % configs improved | n matched |",
        "|---|---|---|---|---|",
    ]
    for _, r in ab.iterrows():
        lines.append(
            f"| {r['feature_set']} | {r['mean_delta_rps']:+.5f} | {r['median_delta_rps']:+.5f} "
            f"| {r['pct_configs_improved']:.0f}% | {r['n_matched']} |"
        )
    lines += [
        "",
        "Negative Δ = improvement over elo-only. Arms that do not improve are",
        "reported as-is — negative ablation results are results.",
    ]

    lines += ["", "## Cross-confederation calibration (inter-confederation test matches)", ""]
    cc = confed_calibration(df)
    lines += [
        "| arm | intercon RPS | intercon draw pred | intercon draw actual |",
        "|---|---|---|---|",
    ]
    for _, r in cc.iterrows():
        lines.append(
            f"| {r['arm']} | {_fmt(r['intercon_rps'])} | {_fmt(r['intercon_draw_pred'], 3)} "
            f"| {_fmt(r['intercon_draw_actual'], 3)} |"
        )
    rps_gain = cc.iloc[1]["intercon_rps"] - cc.iloc[0]["intercon_rps"]
    fixed = "improved" if rps_gain < 0 else "did NOT improve"
    lines += [
        "",
        f"Confederation features {fixed} inter-confederation RPS "
        f"(Δ {rps_gain:+.5f} on average across matched configs).",
        "",
    ]

    gate = gate_check(best)
    lines += [
        "## Regression gate re-check (best config)",
        "",
        f"Train < 2022, test = all competitive matches 2022+ (n={gate['n']}):",
        f"- RPS = **{_fmt(gate['rps'])}** (gate: <= 0.1776) -> "
        f"{'PASS' if gate['rps'] <= 0.1776 else 'FAIL'}",
        f"- draw rate: predicted {_fmt(gate['draw_pred'], 3)} vs actual {_fmt(gate['draw_actual'], 3)}",
        "",
    ]
    REPORT_MD.parent.mkdir(exist_ok=True)
    report_md.write_text("\n".join(lines))
    print(f"wrote {report_md} ({len(df)} cells)")


if __name__ == "__main__":
    write_report()
