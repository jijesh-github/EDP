import numpy as np
import pandas as pd

from services.nb_model import design_matrix, fit_nb


def weekly_district_totals(daily: pd.DataFrame) -> pd.DataFrame:
    """Aggregate daily ward counts into complete Monday-Sunday district weekly totals."""
    work = daily.copy()
    work["visit_date"] = pd.to_datetime(work["visit_date"]).dt.normalize()
    work["week_start"] = work["visit_date"].dt.to_period("W-SUN").dt.start_time

    # Count distinct calendar days per week so partial weeks (e.g. ending on Saturday)
    # are excluded instead of looking like a sudden drop in cases.
    days_per_week = work.groupby("week_start")["visit_date"].nunique()
    complete_weeks = days_per_week[days_per_week == 7].index

    complete = work[work["week_start"].isin(complete_weeks)]
    weekly = (
        complete.groupby(["week_start", "syndrome"])["cases"]
        .sum()
        .unstack(fill_value=0)
        .sort_index()
    )
    return weekly


def seasonal_naive(
    weekly: pd.DataFrame,
    syndrome: str,
    origin: int,
    h: int,
) -> float:
    """Forecast the target week using the same week from one year (52 weeks) earlier."""
    target_idx = origin + h - 1
    lag_idx = target_idx - 52
    if lag_idx < 0:
        raise ValueError("Not enough history for a 52-week seasonal naive forecast.")
    # Copying last year's value sets a strong seasonal benchmark to beat.
    return float(weekly[syndrome].iloc[lag_idx])


def moving_average(
    weekly: pd.DataFrame,
    syndrome: str,
    origin: int,
    k: int = 4,
) -> float:
    """Forecast using the mean of the last k complete weeks before the origin."""
    if origin < k:
        raise ValueError(f"Need at least {k} weeks of history before origin.")
    # Slice origin-k .. origin-1 so no data at or after the origin is touched.
    return float(weekly[syndrome].iloc[origin - k : origin].mean())


def nb_regression_forecast(
    daily_series: pd.Series,
    origin: int,
    h: int,
    annual_after: int = 365,
    annual_K: int = 2,
) -> float:
    """Fit NB2 regression on past daily counts and sum expected counts for target week h."""
    series = daily_series.sort_index()
    dates = pd.DatetimeIndex(pd.to_datetime(series.index)).normalize()
    values = series.to_numpy(dtype=float)

    # Use strictly the first origin*7 days (weeks 0..origin-1) as training history.
    n_hist = origin * 7
    if n_hist > len(values):
        raise ValueError("daily_series does not contain enough days for this origin.")

    hist_dates = dates[:n_hist]
    hist_y = values[:n_hist]
    t0 = hist_dates[0]

    # Enable yearly sine/cosine seasonality only once a full year of data exists.
    active_K = annual_K if n_hist >= annual_after else 0
    X_hist = design_matrix(hist_dates, t0, active_K)
    weights = np.ones(n_hist, dtype=float)
    coefs, _ = fit_nb(X_hist, hist_y, weights)

    # Build future dates strictly from hist_dates[-1] so the forecast never reads
    # beyond the origin slice.
    future_dates = pd.date_range(
        hist_dates[-1] + pd.Timedelta(days=1),
        periods=7 * h,
        freq="D",
    )
    X_future = design_matrix(future_dates, t0, active_K)
    expected_daily = np.exp(np.clip(X_future @ coefs, -8.0, 8.0))

    # The last 7 expected daily values correspond to target week h.
    return float(np.sum(expected_daily[-7:]))


def rolling_origin_eval(
    weekly: pd.DataFrame,
    daily_by_syndrome: dict[str, pd.Series],
    first_origin: int = 52,
    horizons: tuple[int, ...] = (1, 2),
) -> pd.DataFrame:
    """Evaluate all three forecasters across expanding historical origins."""
    n_weeks = len(weekly)
    # Stop at n_weeks - 3 inclusive so target week h=2 (index origin + 1) always exists.
    origins = range(first_origin, n_weeks - 2)
    rows = []

    for syndrome in weekly.columns:
        # Align daily series start with the first complete Monday in `weekly`.
        daily_series = daily_by_syndrome[syndrome].sort_index()
        daily_series = daily_series[daily_series.index >= weekly.index[0]]

        for origin in origins:
            for h in horizons:
                target_idx = origin + h - 1
                actual = float(weekly[syndrome].iloc[target_idx])

                # Each forecaster only receives data strictly before `origin`.
                pred_sn = seasonal_naive(weekly, syndrome, origin, h)
                pred_ma4 = moving_average(weekly, syndrome, origin, k=4)
                pred_nb = nb_regression_forecast(daily_series, origin, h)

                rows.append(
                    {
                        "syndrome": syndrome,
                        "origin": origin,
                        "horizon": h,
                        "origin_week": weekly.index[origin - 1],
                        "target_week": weekly.index[target_idx],
                        "actual": actual,
                        "seasonal_naive": pred_sn,
                        "moving_avg4": pred_ma4,
                        "nb_regression": pred_nb,
                        "err_seasonal_naive": abs(pred_sn - actual),
                        "err_moving_avg4": abs(pred_ma4 - actual),
                        "err_nb_regression": abs(pred_nb - actual),
                    }
                )

    return pd.DataFrame(rows)


def summarise(results: pd.DataFrame) -> pd.DataFrame:
    """Compute Mean Absolute Error (MAE) per method overall and by syndrome."""
    err_cols = {
        "err_seasonal_naive": "seasonal_naive",
        "err_moving_avg4": "moving_avg4",
        "err_nb_regression": "nb_regression",
    }

    # Overall MAE averages across all syndromes for each forecast horizon.
    overall = (
        results.groupby("horizon")[list(err_cols.keys())]
        .mean()
        .rename(columns=err_cols)
        .reset_index()
    )
    overall.insert(0, "syndrome", "ALL")
    overall["n_origins"] = (
        results.groupby("horizon")["origin"].nunique().reindex(overall["horizon"]).to_numpy()
    )

    # Per-syndrome MAE shows where seasonality helps or hurts each disease group.
    per_syn = (
        results.groupby(["syndrome", "horizon"])[list(err_cols.keys())]
        .mean()
        .rename(columns=err_cols)
        .reset_index()
    )
    syn_counts = (
        results.groupby(["syndrome", "horizon"])["origin"].nunique().reset_index(name="n_origins")
    )
    per_syn = per_syn.merge(syn_counts, on=["syndrome", "horizon"], how="left")

    return pd.concat([overall, per_syn], ignore_index=True)
