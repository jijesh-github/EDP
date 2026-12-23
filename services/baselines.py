from collections.abc import Callable

import numpy as np
import pandas as pd


def build_series(
    daily: pd.DataFrame,
) -> tuple[dict[tuple[str, str], pd.Series], dict[str, pd.Series]]:
    """Build per-(syndrome, ward) and district-sum daily case Series."""
    work = daily.copy()
    work["visit_date"] = pd.to_datetime(work["visit_date"])
    work = work.sort_values("visit_date")

    ward_series: dict[tuple[str, str], pd.Series] = {}
    for (syndrome, ward), group in work.groupby(["syndrome", "area_code"], sort=True):
        # Set DatetimeIndex so rolling windows and shift operations align by day.
        series = group.set_index("visit_date")["cases"].astype(float).sort_index()
        ward_series[(str(syndrome), str(ward))] = series

    # Sum across the 12 wards for each syndrome to capture district-wide surges.
    district_series: dict[str, pd.Series] = {}
    for syndrome, group in work.groupby("syndrome", sort=True):
        total = (
            group.groupby("visit_date")["cases"].sum().astype(float).sort_index()
        )
        district_series[str(syndrome)] = total

    return ward_series, district_series


def ears_c2_alerts(
    y: pd.Series,
    threshold: float = 3.0,
    window: int = 7,
    guard: int = 2,
    min_sd: float = 1.0,
) -> pd.Series:
    """Flag days whose count exceeds the guarded rolling baseline by > threshold SDs."""
    # Shift by (guard + 1) so the baseline excludes the most recent `guard` days
    # (days t-2 and t-1 for guard=2); an early rise cannot inflate its own baseline.
    baseline = y.shift(guard + 1).rolling(window)
    base_mean = baseline.mean()
    base_sd = baseline.std(ddof=1)

    # Floor the standard deviation at min_sd so quiet weeks (sd=0) do not explode z.
    denom = np.maximum(base_sd, min_sd)
    z_score = (y - base_mean) / denom

    # Days without a full baseline produce NaN z-scores and safely evaluate to False.
    return (z_score > threshold).fillna(False).astype(bool)


def ward_rule_alerts(
    y: pd.Series,
    window: int = 7,
    min_cases: int = 2,
) -> pd.Series:
    """Flag days when the trailing `window`-day total reaches at least min_cases."""
    # A rolling sum catches small local clusters (e.g. 2 cases in a week) that
    # stay below EARS C2's z-score threshold in low-count wards.
    rolling_sum = y.rolling(window, min_periods=1).sum()
    return (rolling_sum >= min_cases).fillna(False).astype(bool)


def run_detector(
    detector: Callable[[pd.Series], pd.Series],
    ward_series: dict[tuple[str, str], pd.Series],
    district_series: dict[str, pd.Series],
    warmup_days: int = 14,
) -> pd.DataFrame:
    """Run a detector across all district and ward series, returning alert rows only."""
    alert_frames = []

    # Run the detector on both district-level and individual ward-level series.
    tasks: list[tuple[str, str, pd.Series]] = [
        (syndrome, "DIST", series) for syndrome, series in district_series.items()
    ]
    tasks.extend(
        (syndrome, ward, series) for (syndrome, ward), series in ward_series.items()
    )

    for syndrome, unit, series in tasks:
        flags = detector(series).copy()

        # Suppress the first warmup_days days while rolling baselines stabilize.
        if warmup_days > 0:
            flags.iloc[:warmup_days] = False

        alert_dates = flags.index[flags]
        if len(alert_dates) > 0:
            alert_frames.append(
                pd.DataFrame(
                    {
                        "date": alert_dates,
                        "syndrome": syndrome,
                        "unit": unit,
                        "alert": True,
                    }
                )
            )

    if not alert_frames:
        return pd.DataFrame(columns=["date", "syndrome", "unit", "alert"])

    return (
        pd.concat(alert_frames, ignore_index=True)
        .sort_values(["date", "syndrome", "unit"])
        .reset_index(drop=True)
    )
