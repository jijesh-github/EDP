from pathlib import Path

import pandas as pd

from services.baselines import build_series
from services.forecasting import (
    rolling_origin_eval,
    summarise,
    weekly_district_totals,
)

PROJECT_ROOT = Path(__file__).resolve().parent
RESULTS_DIR = PROJECT_ROOT / "results"
DAILY_COUNTS_PATH = RESULTS_DIR / "counts_daily.csv"


def main() -> None:
    # Load zero-filled daily ward counts and build weekly + daily district totals.
    if not DAILY_COUNTS_PATH.exists():
        print(
            f"Missing {DAILY_COUNTS_PATH}. Run 'python run_aggregation.py' first."
        )
        return

    daily = pd.read_csv(DAILY_COUNTS_PATH, parse_dates=["visit_date"])
    weekly = weekly_district_totals(daily)
    _, district_daily = build_series(daily)

    # Run rolling-origin evaluation across 1-week and 2-week forecast horizons.
    details = rolling_origin_eval(
        weekly,
        district_daily,
        first_origin=52,
        horizons=(1, 2),
    )
    mae_table = summarise(details)

    n_origins = details["origin"].nunique()
    print(f"Complete weeks: {len(weekly)} ({weekly.index[0].date()} to {weekly.index[-1].date()})")
    print(f"Number of rolling origins: {n_origins}\n")

    print("=== Overall MAE (cases/week) ===")
    overall = mae_table[mae_table["syndrome"] == "ALL"]
    print(overall.round(2).to_string(index=False))

    print("\n=== Per-Syndrome MAE (cases/week) ===")
    per_syn = mae_table[mae_table["syndrome"] != "ALL"]
    print(per_syn.round(2).to_string(index=False))

    # Save summary MAE and full per-origin predictions for charts and reporting.
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    mae_path = RESULTS_DIR / "forecast_mae.csv"
    details_path = RESULTS_DIR / "forecast_details.csv"
    mae_table.to_csv(mae_path, index=False)
    details.to_csv(details_path, index=False)

    print(f"\nSaved: {mae_path}")
    print(f"Saved: {details_path}")


if __name__ == "__main__":
    main()
