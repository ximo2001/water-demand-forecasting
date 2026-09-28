from dataclasses import dataclass


@dataclass(frozen=True)
class Split:
    """Positional (not label-based) boundaries into a sequence, so the same split works
    whether the caller indexes a numpy array or a pandas object via `.iloc`."""

    train_end: int
    test_start: int
    test_end: int


def growing_window_splits(
    n_samples: int,
    horizon: int,
    step: int,
    min_train_size: int,
    test_size: int | None = None,
    gap: int = 0,
) -> list[Split]:
    """Expanding-window (a.k.a. growing-window) time series cross-validation: each split's
    training set is `[0, train_end)`, always starting at 0 and growing by `step` samples
    every split, and its test set is the next block right after it — never shuffled, never
    using future data to predict the past.

    `test_size` decouples the length of the scored test block from `horizon`. By default it
    equals `horizon` (one block of exactly the forecast horizon, the original behaviour). Set
    it larger (e.g. `720` for a 30-day block with hourly data) to score many forecast origins
    per split instead of just `horizon` of them.

    `gap` inserts a purge between the end of training and the start of the test block
    (`test_start = train_end + gap`). With a direct model, the last training pair's target sits
    `horizon` steps after `train_end`, so `gap = horizon` removes the overlap between the last
    training label and the first test origins. It defaults to `0` for backward compatibility.

    `step` is only the training-set growth increment. `step == test_size` tiles the test blocks
    contiguously with no gap or overlap between consecutive blocks.
    """
    if horizon <= 0:
        raise ValueError("horizon must be positive")
    if step <= 0:
        raise ValueError("step must be positive")
    if min_train_size <= 0:
        raise ValueError("min_train_size must be positive")
    if test_size is not None and test_size <= 0:
        raise ValueError("test_size must be positive when given")
    if gap < 0:
        raise ValueError("gap must not be negative")

    block = horizon if test_size is None else test_size

    splits = []
    train_end = min_train_size
    while train_end + gap + block <= n_samples:
        test_start = train_end + gap
        splits.append(
            Split(train_end=train_end, test_start=test_start, test_end=test_start + block)
        )
        train_end += step
    return splits


def anchored_backtest_splits(
    train_end: int,
    eval_start: int,
    eval_end: int,
    block_size: int,
    gap: int = 0,
) -> list[Split]:
    """Splits for a backtest with a *single* fixed training anchor: every split trains on
    `[0, train_end)` and the region `[eval_start + gap, eval_end)` is tiled into consecutive
    blocks of `block_size`, each block a separate `Split` so per-block metrics fall straight
    out of the evaluation loop (e.g. `block_size = 24` gives one metric per day over a year).

    Unlike `growing_window_splits`, `train_end` never grows — this isolates how a model's error
    evolves as it ages, with no retraining. A trailing partial block is dropped.
    """
    if train_end <= 0:
        raise ValueError("train_end must be positive")
    if block_size <= 0:
        raise ValueError("block_size must be positive")
    if gap < 0:
        raise ValueError("gap must not be negative")
    if eval_start < train_end:
        raise ValueError("eval_start must not be before train_end (no future leakage)")

    splits = []
    test_start = eval_start + gap
    while test_start + block_size <= eval_end:
        splits.append(
            Split(train_end=train_end, test_start=test_start, test_end=test_start + block_size)
        )
        test_start += block_size
    return splits
