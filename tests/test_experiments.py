import pandas as pd

from src.experiments import FEATURE_SETS, all_configs, config_id, load_done_ids


def test_grid_has_expected_size():
    configs = all_configs()
    assert len(configs) == 18 * 3 * 3 * 4 * 12 == 7776
    assert len({c["config_id"] for c in configs}) == 7776


def test_config_id_stable_and_order_independent():
    cfg = {
        "elo": {"k_base": 32, "regress_per_year": 0.1, "margin_mult": True},
        "window": "1990-01-01",
        "friendly_weight": 0.5,
        "feature_set": "elo_form",
        "lgb": {"num_leaves": 31, "learning_rate": 0.1, "min_child_samples": 20},
    }
    reordered = {k: cfg[k] for k in reversed(list(cfg))}
    assert config_id(cfg) == config_id(reordered)


def test_feature_sets_are_cumulative():
    sets = list(FEATURE_SETS.values())
    for smaller, larger in zip(sets, sets[1:]):
        assert set(smaller) < set(larger)


def test_load_done_ids_roundtrip(tmp_path):
    p = tmp_path / "grid.csv"
    assert load_done_ids(p) == set()
    pd.DataFrame({"config_id": ["abc", "def"], "mean_rps": [0.2, 0.19]}).to_csv(p, index=False)
    assert load_done_ids(p) == {"abc", "def"}
