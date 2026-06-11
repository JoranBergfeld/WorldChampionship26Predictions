import pandas as pd
import pytest

from src.elo import Elo


def _mini_df(rows):
    df = pd.DataFrame(
        rows,
        columns=["date", "home_team", "away_team", "home_score", "away_score", "neutral", "is_friendly"],
    )
    df["date"] = pd.to_datetime(df["date"])
    df["match_id"] = range(len(df))
    return df


BASE = [
    ("2020-01-01", "A", "B", 2, 0, True, False),
    ("2020-01-05", "B", "C", 1, 1, True, False),
    ("2020-01-09", "A", "C", 0, 3, True, False),
    ("2020-01-12", "C", "A", 1, 0, True, False),
]


def test_pre_match_ratings_start_at_initial():
    out = Elo(initial=1500).run(_mini_df(BASE))
    assert out.loc[0, "elo_home"] == 1500
    assert out.loc[0, "elo_away"] == 1500


def test_winner_gains_rating():
    df = _mini_df(BASE)
    out = Elo().run(df)
    # A beat B in match 0; A's next appearance is match 2 (home side).
    assert out.loc[2, "elo_home"] > 1500


def test_match_result_does_not_affect_own_pre_match_rating():
    df = _mini_df(BASE)
    flipped = df.copy()
    flipped.loc[3, ["home_score", "away_score"]] = [0, 9]
    out_a, out_b = Elo().run(df), Elo().run(flipped)
    pd.testing.assert_frame_equal(out_a, out_b)


def test_zero_sum_without_regression():
    # Append probe matches so each team's post-BASE rating surfaces as a
    # pre-match rating; updates are zero-sum so the total stays 3 * 1500.
    probe = BASE + [
        ("2020-02-01", "A", "B", 0, 0, True, False),
        ("2020-02-05", "C", "A", 0, 0, True, False),
    ]
    out = Elo(regress_per_year=0.0).run(_mini_df(probe))
    a_pre = out.loc[4, "elo_home"]   # A after matches 0-3
    b_pre = out.loc[4, "elo_away"]   # B after matches 0-3 (B not in 2,3)
    c_pre = out.loc[5, "elo_home"]   # C after matches 0-3 (C not in 4)
    assert a_pre + b_pre + c_pre == pytest.approx(4500.0)


def test_neutral_draw_between_equals_is_no_op_but_home_draw_is_not():
    neutral_draw = _mini_df([("2020-01-01", "A", "B", 1, 1, True, False),
                             ("2020-01-05", "A", "B", 0, 0, True, False)])
    out = Elo(home_adv=80).run(neutral_draw)
    assert out.loc[1, "elo_home"] == 1500  # no change from a neutral draw of equals

    home_draw = _mini_df([("2020-01-01", "A", "B", 1, 1, False, False),
                          ("2020-01-05", "A", "B", 0, 0, False, False)])
    out = Elo(home_adv=80).run(home_draw)
    assert out.loc[1, "elo_home"] < 1500  # home side underperformed expectation


def test_margin_multiplier_scales_update():
    small = _mini_df([("2020-01-01", "A", "B", 1, 0, True, False),
                      ("2020-01-05", "A", "B", 0, 0, True, False)])
    big = _mini_df([("2020-01-01", "A", "B", 5, 0, True, False),
                    ("2020-01-05", "A", "B", 0, 0, True, False)])
    gain_small = Elo(margin_mult=True).run(small).loc[1, "elo_home"] - 1500
    gain_big = Elo(margin_mult=True).run(big).loc[1, "elo_home"] - 1500
    assert gain_big == pytest.approx(gain_small * (11 + 5) / 8)
    gain_big_off = Elo(margin_mult=False).run(big).loc[1, "elo_home"] - 1500
    assert gain_big_off == pytest.approx(gain_small)


def test_yearly_regression_pulls_to_initial():
    df = _mini_df([("2020-01-01", "A", "B", 5, 0, True, False),
                   ("2021-01-05", "A", "B", 0, 0, True, False)])
    no_reg = Elo(regress_per_year=0.0).run(df).loc[1, "elo_home"]
    reg = Elo(regress_per_year=0.2).run(df).loc[1, "elo_home"]
    assert 1500 < reg < no_reg
    assert reg - 1500 == pytest.approx((no_reg - 1500) * 0.8)


def test_friendly_k_factor_dampens_update():
    comp = _mini_df([("2020-01-01", "A", "B", 1, 0, True, False),
                     ("2020-01-05", "A", "B", 0, 0, True, False)])
    fr = _mini_df([("2020-01-01", "A", "B", 1, 0, True, True),
                   ("2020-01-05", "A", "B", 0, 0, True, False)])
    gain_comp = Elo(friendly_k_factor=0.5).run(comp).loc[1, "elo_home"] - 1500
    gain_fr = Elo(friendly_k_factor=0.5).run(fr).loc[1, "elo_home"] - 1500
    assert gain_fr == pytest.approx(gain_comp * 0.5)
