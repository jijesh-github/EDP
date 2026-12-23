import numpy as np
import pandas as pd

from services.nb_model import design_matrix, detect_nb_cusum, fit_nb, nb_tail_prob


def test_design_matrix_shape_and_sunday_dummy():
    # 2026-01-05 is Monday (dayofweek=0); 2026-01-11 is Sunday (dayofweek=6).
    dates = pd.date_range("2026-01-05", periods=7, freq="D")
    annual_K = 2
    X = design_matrix(dates, t0=dates[0], annual_K=annual_K)

    assert X.shape == (7, 1 + 6 + 2 * annual_K)
    # Monday has intercept 1 and all Tue..Sun dummies set to 0.
    assert np.allclose(X[0, :7], [1, 0, 0, 0, 0, 0, 0])
    # Sunday has intercept 1 and Sunday dummy (column index 6) set to 1.
    assert np.allclose(X[6, :7], [1, 0, 0, 0, 0, 0, 1])


def test_fit_nb_recovers_known_mean():
    # Simulate Poisson-like counts with true mean 5 and check the intercept is near log(5).
    rng = np.random.default_rng(42)
    dates = pd.date_range("2026-01-01", periods=300, freq="D")
    y = rng.poisson(lam=5.0, size=len(dates)).astype(float)
    X = design_matrix(dates, t0=dates[0], annual_K=0)
    weights = np.ones(len(dates), dtype=float)

    coefs, alpha = fit_nb(X, y, weights)

    assert abs(coefs[0] - np.log(5.0)) < 0.15
    assert 0.02 <= alpha <= 2.0


def test_nb_tail_prob_bounds_and_monotonic():
    probs = [nb_tail_prob(y, mu=5.0, alpha=0.2) for y in [0, 3, 5, 10, 20]]

    assert all(0.0 <= p <= 1.0 for p in probs)
    assert probs[0] == 1.0
    assert all(probs[i] > probs[i + 1] for i in range(len(probs) - 1))


def test_detect_nb_cusum_spike_and_warmup():
    # Flat mean-5 series with a single +20 spike (observed=25) on day 70.
    dates = pd.date_range("2026-01-01", periods=90, freq="D")
    values = np.full(90, 5.0, dtype=float)
    values[70] = 25.0
    series = pd.Series(values, index=dates)

    result = detect_nb_cusum(series, min_history=56)

    # Warmup period must have NaN estimates and zero alerts.
    assert not result["alert"].iloc[:56].any()
    assert result["expected"].iloc[:56].isna().all()

    # Spike day must trigger; nearly all normal days must stay quiet.
    assert bool(result["alert"].iloc[70]) is True
    normal_mask = np.ones(len(result), dtype=bool)
    normal_mask[70] = False
    assert result["alert"].iloc[normal_mask].mean() < 0.05


def test_detect_nb_cusum_uses_past_only():
    # Changing the final day's count must never alter any earlier day's outputs.
    dates = pd.date_range("2026-01-01", periods=80, freq="D")
    values = np.full(80, 5.0, dtype=float)
    s1 = pd.Series(values.copy(), index=dates)

    modified = values.copy()
    modified[-1] = 100.0
    s2 = pd.Series(modified, index=dates)

    res1 = detect_nb_cusum(s1, min_history=56)
    res2 = detect_nb_cusum(s2, min_history=56)

    pd.testing.assert_frame_equal(res1.iloc[:-1], res2.iloc[:-1])
