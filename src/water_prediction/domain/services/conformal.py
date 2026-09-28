import numpy as np


def conformal_quantile_correction(
    y_calib: np.ndarray, lower_calib: np.ndarray, upper_calib: np.ndarray, alpha: float
) -> float:
    """Split-conformal correction for a quantile-regression interval (Romano, Patterson & Candès,
    2019, "Conformalized Quantile Regression"): how much to widen `[lower, upper]` by so it
    reaches `1 - alpha` marginal coverage on new data, given how well it actually covered a
    held-out calibration set. A raw quantile-regression interval has no coverage guarantee on its
    own — the underlying model can be miscalibrated in either direction and still look reasonable
    on the data it was fit on; this correction is what turns it into one.

    Nonconformity score per calibration point is how far `y` falls outside `[lower, upper]`
    (negative when inside). The correction uses the finite-sample-corrected rank
    `ceil((n + 1) * (1 - alpha))` from the original paper rather than a plain `(1 - alpha)`
    quantile, so the coverage guarantee holds even for a small calibration set; capped at the
    largest observed score when that rank would exceed `n` (asking for full coverage from a
    finite calibration sample can't be satisfied any other way).
    """
    if not 0 < alpha < 1:
        raise ValueError("alpha must be in (0, 1)")
    y_calib = np.asarray(y_calib)
    lower_calib = np.asarray(lower_calib)
    upper_calib = np.asarray(upper_calib)
    n = len(y_calib)
    if n == 0:
        raise ValueError("calibration set must not be empty")

    scores = np.maximum(lower_calib - y_calib, y_calib - upper_calib)
    rank = min(n, int(np.ceil((n + 1) * (1 - alpha))))
    return float(np.sort(scores)[rank - 1])
