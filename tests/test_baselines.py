import pandas as pd

from services.baselines import (
    build_series,
    ears_c2_alerts,
    run_detector,
    ward_rule_alerts,
)


def test_ears_c2_spike_on_flat_zeros():
    # A flat series of zeros with a single spike of 10 should trigger only on the spike day.
    dates = pd.date_range("2026-01-01", periods=20, freq="D")
    values = [0] * 20
    values[15] = 10
    y = pd.Series(values, index=dates, dtype=float)

    alerts = ears_c2_alerts(y)

    assert list(alerts.index[alerts]) == [dates[15]]


def test_ward_rule_threshold_in_seven_day_window():
    # One case inside a 7-day window must not trigger; two cases within 7 days must trigger.
    dates = pd.date_range("2026-01-01", periods=20, freq="D")

    one_case = pd.Series([0] * 20, index=dates, dtype=float)
    one_case.iloc[10] = 1
    assert not ward_rule_alerts(one_case, window=7, min_cases=2).any()

    two_cases = pd.Series([0] * 20, index=dates, dtype=float)
    two_cases.iloc[10] = 1
    two_cases.iloc[14] = 1
    alerts = ward_rule_alerts(two_cases, window=7, min_cases=2)

    # Window holds 2 cases starting on day 14 until day 10 rolls out on day 17.
    assert bool(alerts.iloc[14]) is True
    assert bool(alerts.iloc[16]) is True
    assert bool(alerts.iloc[17]) is False


def test_build_series_and_warmup_suppression():
    # Verify build_series sums wards into district series and run_detector respects warmup.
    dates = pd.date_range("2026-01-01", periods=20, freq="D")
    rows = []
    for d in dates:
        rows.append({"visit_date": d, "area_code": "W01", "syndrome": "ILI", "cases": 0})
        rows.append({"visit_date": d, "area_code": "W02", "syndrome": "ILI", "cases": 0})
    daily = pd.DataFrame(rows)
    # Put two cases during warmup (days 2 and 3) so they should be suppressed.
    daily.loc[(daily["visit_date"] == dates[2]) & (daily["area_code"] == "W01"), "cases"] = 2

    ward_series, district_series = build_series(daily)
    assert district_series["ILI"].loc[dates[2]] == 2

    alerts = run_detector(
        ward_rule_alerts, ward_series, district_series, warmup_days=14
    )
    assert alerts.empty
