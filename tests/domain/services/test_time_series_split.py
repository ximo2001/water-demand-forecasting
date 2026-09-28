import pytest

from water_prediction.domain.services.time_series_split import (
    Split,
    anchored_backtest_splits,
    growing_window_splits,
)


def test_growing_window_splits_expand_train_and_shift_test():
    splits = growing_window_splits(n_samples=10, horizon=2, step=2, min_train_size=4)

    assert splits == [
        Split(train_end=4, test_start=4, test_end=6),
        Split(train_end=6, test_start=6, test_end=8),
        Split(train_end=8, test_start=8, test_end=10),
    ]


def test_growing_window_splits_empty_when_not_enough_samples():
    assert growing_window_splits(n_samples=3, horizon=2, step=1, min_train_size=4) == []


@pytest.mark.parametrize("kwarg", ["horizon", "step", "min_train_size"])
def test_growing_window_splits_rejects_non_positive_params(kwarg):
    kwargs = {"n_samples": 10, "horizon": 2, "step": 2, "min_train_size": 4, kwarg: 0}

    with pytest.raises(ValueError):
        growing_window_splits(**kwargs)


def test_growing_window_splits_test_size_decoupled_from_horizon():
    splits = growing_window_splits(n_samples=24, horizon=2, step=5, min_train_size=4, test_size=5)

    assert splits == [
        Split(train_end=4, test_start=4, test_end=9),
        Split(train_end=9, test_start=9, test_end=14),
        Split(train_end=14, test_start=14, test_end=19),
        Split(train_end=19, test_start=19, test_end=24),
    ]


def test_growing_window_splits_contiguous_tiling_when_step_equals_test_size():
    splits = growing_window_splits(n_samples=30, horizon=1, step=6, min_train_size=6, test_size=6)

    test_starts = [s.test_start for s in splits]
    assert test_starts == [6, 12, 18, 24]
    assert all(s.test_end - s.test_start == 6 for s in splits)
    assert all(s.test_start >= s.train_end for s in splits)


def test_growing_window_splits_gap_purges_between_train_and_test():
    splits = growing_window_splits(
        n_samples=30, horizon=2, step=4, min_train_size=6, test_size=2, gap=3
    )

    assert splits
    assert all(s.test_start == s.train_end + 3 for s in splits)
    assert all(s.test_end <= 30 for s in splits)


@pytest.mark.parametrize("bad", [{"test_size": 0}, {"test_size": -1}, {"gap": -1}])
def test_growing_window_splits_rejects_bad_test_size_or_gap(bad):
    kwargs = {"n_samples": 20, "horizon": 2, "step": 2, "min_train_size": 4, **bad}

    with pytest.raises(ValueError):
        growing_window_splits(**kwargs)


def test_anchored_backtest_splits_share_one_training_anchor():
    splits = anchored_backtest_splits(train_end=100, eval_start=100, eval_end=196, block_size=24)

    assert [s.train_end for s in splits] == [100, 100, 100, 100]
    assert [s.test_start for s in splits] == [100, 124, 148, 172]
    assert all(s.test_end - s.test_start == 24 for s in splits)


def test_anchored_backtest_splits_respect_gap_and_drop_partial_block():
    splits = anchored_backtest_splits(
        train_end=100, eval_start=100, eval_end=180, block_size=24, gap=24
    )

    assert [s.test_start for s in splits] == [124, 148]  # 172..196 would overrun eval_end=180


def test_anchored_backtest_splits_rejects_eval_before_train():
    with pytest.raises(ValueError):
        anchored_backtest_splits(train_end=100, eval_start=50, eval_end=200, block_size=24)
