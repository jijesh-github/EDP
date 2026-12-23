from pathlib import Path

import pandas as pd

from services.baselines import (
    build_series,
    ears_c2_alerts,
    run_detector,
    ward_rule_alerts,
)
from services.replay import score_replay

PROJECT_ROOT = Path(__file__).resolve().parent
RESULTS_DIR = PROJECT_ROOT / "results"
DAILY_COUNTS_PATH = RESULTS_DIR / "counts_daily.csv"
OUTBREAKS_PATH = PROJECT_ROOT / "outbreak_records.csv"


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
    n_days = daily["visit_date"].nunique()

    # Build aligned ward and district daily Series once for both detectors.
    ward_series, district_series = build_series(daily)

    detectors = {
        "ears_c2": ears_c2_alerts,
        "ward_rule": ward_rule_alerts,
    }

    per_outbreak_frames = []
    summary_rows = []

    for name, detector_fn in detectors.items():
        # Run each detector with the standard 14-day warmup, then score against outbreaks.
        alerts = run_detector(
            detector_fn, ward_series, district_series, warmup_days=14
        )
        per_outbreak_df, summary = score_replay(alerts, outbreaks, n_days=n_days)

        per_outbreak_df.insert(0, "detector", name)
        per_outbreak_frames.append(per_outbreak_df)

        summary_rows.append({"detector": name, **summary})

        print(f"=== Detector: {name} ===")
        print("Summary:")
        for key, value in summary.items():
            if isinstance(value, float):
                print(f"  {key}: {value:.4f}")
            else:
                print(f"  {key}: {value}")

        print("\nPer-outbreak results:")
        print(per_outbreak_df.to_string(index=False))
        print()

    # Combine both detectors into tidy CSV tables for reporting and later comparison.
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    all_per_outbreak = pd.concat(per_outbreak_frames, ignore_index=True)
    all_summary = pd.DataFrame(summary_rows)

    per_outbreak_path = RESULTS_DIR / "baseline_per_outbreak.csv"
    summary_path = RESULTS_DIR / "baseline_summary.csv"
    all_per_outbreak.to_csv(per_outbreak_path, index=False)
    all_summary.to_csv(summary_path, index=False)

    print(f"Saved: {per_outbreak_path}")
    print(f"Saved: {summary_path}")


if __name__ == "__main__":
    main()
