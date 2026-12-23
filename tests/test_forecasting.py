import numpy as np
import pandas as pd

from services.forecasting import (
    moving_average,
    nb_regression_forecast,
    seasonal_naive,
    weekly_district_totals,
)


def test_weekly_district_totals_drops_incomplete_last_week():
    # 2 full weeks (14 days) + 3 days of a third incomplete week = 17 days.
    dates = pd.date_range("2026-01-05", periods=17, freq="D")  # starts Monday
    rows = []
    for d in dates:
        rows.append({"visit_date": d, "area_code": "W01", "syndrome": "ILI", "cases": 2})
        rows.append({"visit_date": d, "area_code": "W02", "syndrome": "ILI", "cases": 3})
    daily = pd.DataFrame(rows)

    weekly = weekly_district_totals(daily)

    # Third week has only 3 days and must be dropped.
    assert len(weekly) == 2
    assert list(weekly["ILI"]) == [35, 35]  # (2 + 3) * 7 = 35 cases per week


def test_seasonal_naive_returns_52_weeks_earlier():
    weeks = pd.date_range("2025-01-06", periods=60, freq="7D")
    weekly = pd.DataFrame({"AFIR": np.arange(60, dtype=float)}, index=weeks)

    # origin=54, h=1 -> target=54 -> lag=2; h=2 -> target=55 -> lag=3.
    assert seasonal_naive(weekly, "AFIR", origin=54, h=1) == 2.0
    assert seasonal_naive(weekly, "AFIR", origin=54, h=2) == 3.0


def test_moving_average_last_four_weeks():
    weeks = pd.date_range("2026-01-05", periods=10, freq="7D")
    weekly = pd.DataFrame({"ILI": [1, 2, 3, 4, 10, 20, 30, 40, 99, 99]}, index=weeks)

    # Weeks 4..7 before origin=8 are [10, 20, 30, 40] -> mean = 25.0.
    assert moving_average(weekly, "ILI", origin=8, k=4) == 25.0


def test_nb_regression_forecast_constant_series():
    # Constant 5 cases/day over 20 weeks -> next 7-day forecast should be ~35.
    dates = pd.date_range("2026-01-05", periods=20 * 7, freq="D")
    daily = pd.Series(np.full(len(dates), 5.0), index=dates)

    pred_h1 = nb_regression_forecast(daily, origin=16, h=1)
    pred_h2 = nb_regression_forecast(daily, origin=16, h=2)

    assert abs(pred_h1 - 35.0) < 0.5
    assert abs(pred_h2 - 35.0) < 0.5


def test_forecasts_ignore_future_values_after_origin():
    weeks = pd.date_range("2025-01-06", periods=60, freq="7D")
    values = np.full(60, 10.0)
    w1 = pd.DataFrame({"ENTERIC": values.copy()}, index=weeks)
    w2 = pd.DataFrame({"ENTERIC": values.copy()}, index=weeks)
    w2.iloc[55:] = 999.0

    # Changing weeks >= origin (55) must not change seasonal_naive or moving_average.
    assert seasonal_naive(w1, "ENTERIC", 55, 1) == seasonal_naive(w2, "ENTERIC", 55, 1)
    assert moving_average(w1, "ENTERIC", 55, 4) == moving_average(w2, "ENTERIC", 55, 4)

    # Changing days >= origin*7 must not change nb_regression_forecast.
    dates = pd.date_range("2026-01-05", periods=16 * 7, freq="D")
    d1 = pd.Series(np.full(len(dates), 5.0), index=dates)
    d2 = d1.copy()
    d2.iloc[12 * 7 :] = 999.0

    assert nb_regression_forecast(d1, origin=12, h=1) == nb_regression_forecast(
        d2, origin=12, h=1
    )
    assert nb_regression_forecast(d1, origin=12, h=2) == nb_regression_forecast(
        d2, origin=12, h=2
    )
