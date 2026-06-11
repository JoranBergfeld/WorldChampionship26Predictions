from src.data import load_results
from src.folds import FOLDS


def test_folds_have_expected_sizes_and_no_overlap():
    df = load_results()
    expected = {"wc2018": 64, "euro_copa_2021": 51 + 28, "wc2022": 64, "euro_copa_2024": 51 + 32}
    for fold in FOLDS:
        train = df[fold.train_mask(df)]
        test = df[fold.test_mask(df)]
        assert len(test) == expected[fold.name], (fold.name, len(test))
        assert train["date"].max() < test["date"].min()
        assert not test["is_friendly"].any()
