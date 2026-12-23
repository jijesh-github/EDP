from pathlib import Path

import pandas as pd

from services.baselines import (
    build_series,
    ears_c2_alerts,
    run_detector,
    ward_rule_alerts,
)
from services.nb_model import detect_nb_cusum
from services.replay import score_replay_v2

PROJECT_ROOT = Path(__file__).resolve().parent
RESULTS_DIR = PROJECT_ROOT / "results"
DAILY_COUNTS_PATH = RESULTS_DIR / "counts_daily.csv"
OUTBREAKS_PATH = PROJECT_ROOT / "outbreak_records.csv"
WARMUP_DAYS = 56


def run_nb_cusum_district(district_series: dict[str, pd.Series]) -> pd.DataFrame:
    """Run detect_nb_cusum on each district syndrome series and return alert rows."""
    frames = []
    for syndrome, series in district_series.items():
        res = detect_nb_cusum(series, min_history=WARMUP_DAYS)
        alert_dates = res.index[res["alert"]]
        if len(alert_dates) > 0:
            frames.append(
                pd.DataFrame(
                    {
                        "date": alert_dates,
                        "syndrome": syndrome,
                        "unit": "DIST",
                        "alert": True,
                    }
                )
            )
    if not frames:
        return pd.DataFrame(columns=["date", "syndrome", "unit", "alert"])
    return (
        pd.concat(frames, ignore_index=True)
        .sort_values(["date", "syndrome", "unit"])
        .reset_index(drop=True)
    )


def main() -> None:
    # Load daily zero-filled surveillance counts and the historical outbreak registry.
    if not DAILY_COUNTS_PATH.exists():
        print(
            f"Missing {DAILY_COUNTS_PATH}. Run 'python run_aggregation.py' first."
        )
        return
    if not OUTBREAKS_PATH.exists():
        print(f"Missing {OUTBREAKS_PATH}. Ensure outbreak_records.csv is in the project root.")
        return

    daily = pd.read_csv(DAILY_COUNTS_PATH, parse_dates=["visit_date"])
    outbreaks = pd.read_csv(
        OUTBREAKS_PATH,
        parse_dates=["start_date", "end_date", "recognition_date"],
    )

    daily_index = pd.DatetimeIndex(sorted(daily["visit_date"].unique()))
    ward_series, district_series = build_series(daily)

    ward_units = list(ward_series.keys())
    dist_units = [(syn, "DIST") for syn in district_series]

    # Define the four configurations so each is evaluated on the exact same post-warmup window.
    configs = [
        (
            "ward_rule_48_wards",
            run_detector(ward_rule_alerts, ward_series, {}, warmup_days=WARMUP_DAYS),
            ward_units,
        ),
        (
            "ears_c2_4_district",
            run_detector(ears_c2_alerts, {}, district_series, warmup_days=WARMUP_DAYS),
            dist_units,
        ),
        (
            "ears_c2_48_wards_plus_4_dist",
            run_detector(
                ears_c2_alerts, ward_series, district_series, warmup_days=WARMUP_DAYS
            ),
            dist_units + ward_units,
        ),
        (
            "nb_cusum_4_district",
            run_nb_cusum_district(district_series),
            dist_units,
        ),
    ]

    summary_rows = []
    per_outbreak_frames = []

    for name, alerts, units_run in configs:
        per_ob_df, summary = score_replay_v2(
            alerts,
            outbreaks,
            daily_index=daily_index,
            warmup_days=WARMUP_DAYS,
            buffer_days=7,
            units_run=units_run,
        )
        per_ob_df.insert(0, "config", name)
        per_outbreak_frames.append(per_ob_df)

        summary_rows.append(
            {
                "config": name,
                "detected": f"{summary['outbreaks_detected']}/{summary['outbreaks_total']}",
                "median_lead": round(summary["median_lead_days"], 2),
                "mean_lead": round(summary["mean_lead_days"], 2),
                "min_lead": round(summary["min_lead_days"], 2),
                "share_warned_earlier": round(summary["share_warned_earlier"], 4),
                "false_alerts_per_month": round(summary["false_alerts_per_month"], 2),
                "false_alert_day_rate_pct": round(summary["false_alert_day_rate_pct"], 2),
            }
        )

    summary_df = pd.DataFrame(summary_rows)
    per_ob_all = pd.concat(per_outbreak_frames, ignore_index=True)

    # Print comparison summary and side-by-side per-outbreak lead times.
    print(f"Evaluation window starts: {daily_index[WARMUP_DAYS].date()} (warmup={WARMUP_DAYS} days)")
    excluded = (
        outbreaks.loc[
            outbreaks["start_date"] < daily_index[WARMUP_DAYS], "outbreak_id"
        ].tolist()
    )
    print(f"Excluded in warm-up: {excluded}\n")

    print("=== Detector Comparison Summary ===")
    print(summary_df.to_string(index=False))

    print("\n=== Per-Outbreak Lead Days (blank = undetected or ongoing) ===")
    pivot_leads = per_ob_all.pivot(
        index=["outbreak_id", "syndrome", "disease", "status"],
        columns="config",
        values="lead_days",
    )
    # Keep column order identical to the summary table.
    col_order = [name for name, _, _ in configs]
    pivot_leads = pivot_leads[col_order]
    print(pivot_leads.to_string())

    # Save tidy summary and per-outbreak CSV files for downstream charts/reports.
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    summary_path = RESULTS_DIR / "comparison_summary.csv"
    per_ob_path = RESULTS_DIR / "comparison_per_outbreak.csv"
    summary_df.to_csv(summary_path, index=False)
    per_ob_all.to_csv(per_ob_path, index=False)
    print(f"\nSaved: {summary_path}")
    print(f"Saved: {per_ob_path}")


if __name__ == "__main__":
    main()
