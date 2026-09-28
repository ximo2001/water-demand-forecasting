import pandas as pd

from water_prediction.domain.services.feature_selection import select_columns


def test_select_columns_keeps_original_column_order_not_names_order():
    X = pd.DataFrame({"a": [1], "b": [2], "c": [3], "d": [4]})

    out = select_columns(X, ["d", "b", "a"])

    assert list(out.columns) == ["a", "b", "d"]  # X's order, not ["d", "b", "a"]


def test_select_columns_ignores_names_not_in_the_frame():
    X = pd.DataFrame({"a": [1], "b": [2]})

    out = select_columns(X, ["a", "z", "b", "also_missing"])

    assert list(out.columns) == ["a", "b"]


def test_select_columns_returns_a_view_of_the_same_rows():
    X = pd.DataFrame({"a": [1, 2, 3], "b": [4, 5, 6]})

    out = select_columns(X, ["a"])

    assert out.shape == (3, 1)
    assert list(out["a"]) == [1, 2, 3]
