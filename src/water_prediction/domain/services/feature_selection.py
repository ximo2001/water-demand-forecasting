from collections.abc import Iterable

import pandas as pd


def select_columns(X: pd.DataFrame, names: Iterable[str]) -> pd.DataFrame:
    """Keep only the columns in `names`, in `X`'s original column order (not the order of
    `names`). Column order is kept deliberately: with a collinear feature table, XGBoost's
    histogram split-finding breaks near-identical gain ties by column position, so reordering
    the columns measurably changes its output even when the set of columns is the same.

    Names not present in `X` are ignored (a K-truncated ranking can name a column that a
    smaller feature build didn't produce)."""
    wanted = set(names)
    kept = [c for c in X.columns if c in wanted]
    return X[kept]
