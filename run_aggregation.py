from pathlib import Path

import pandas as pd

from services.aggregation import (
    build_daily_counts,
    build_district_counts,
    build_weekly_by_age,
    build_weekly_counts,
    run_mapping,
    save_counts,
)
from services.classifier import DEFAULT_MODEL_PATH, load_classifier

PROJECT_ROOT = Path(__file__).resolve().parent
PROCESSED_DIR = PROJECT_ROOT / "processed"
RESULTS_DIR = PROJECT_ROOT / "results"


def find_latest_csv(folder: Path, pattern: str) -> Path | None:
    """Return the newest CSV matching pattern so reruns pick up the latest cleaned pair."""
    if not folder.exists():
        return None
    matches = sorted(folder.glob(pattern))
    if not matches:
        return None
    return matches[-1]


def main() -> None:
    # Load the latest cleaned OPD and AYUSH datasets with parsed visit dates.
    opd_path = find_latest_csv(PROCESSED_DIR, "clean_*opd*.csv")
    ayush_path = find_latest_csv(PROCESSED_DIR, "clean_*ayush*.csv")
    if opd_path is None or ayush_path is None:
        print(
            "Missing cleaned OPD/AYUSH CSV files in processed/. "
            "Start the API (uvicorn main:app --reload) and upload both files at "
            "POST /upload/csv (/docs) first."
        )
        return
    print(f"Loading OPD:   {opd_path}")
    print(f"Loading AYUSH: {ayush_path}")

    opd_df = pd.read_csv(opd_path, parse_dates=["visit_date"])
    ayush_df = pd.read_csv(ayush_path, parse_dates=["visit_date"])
    combined = pd.concat([opd_df, ayush_df], ignore_index=True)

    # Load the trained fallback classifier saved during evaluation.
    if not DEFAULT_MODEL_PATH.exists():
        print(
            f"Missing trained classifier at {DEFAULT_MODEL_PATH}. "
            "Run 'python evaluate_classifier.py' first."
        )
        return
    model = load_classifier(DEFAULT_MODEL_PATH)

    # Run hybrid syndrome mapping once, then build all surveillance count tables.
    mapped_df = run_mapping(combined, model)
    daily_df = build_daily_counts(mapped_df)
    weekly_df = build_weekly_counts(mapped_df)
    weekly_by_age_df = build_weekly_by_age(mapped_df)
    district_weekly_df = build_district_counts(mapped_df, freq="W")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    saved = save_counts(
        daily_df,
        weekly_df,
        weekly_by_age_df,
        district_weekly_df,
        results_dir=RESULTS_DIR,
    )

    # Print key sanity-check summaries so totals and dimensions can be verified quickly.
    print(f"\nTotal mapped rows: {len(mapped_df)}")
    print("Rows per syndrome:")
    print(mapped_df["syndrome"].value_counts(dropna=False).to_string())

    min_date = mapped_df["visit_date"].min().date()
    max_date = mapped_df["visit_date"].max().date()
    num_weeks = district_weekly_df["date"].nunique()
    print(f"\nDate range: {min_date} to {max_date}")
    print(f"Number of weeks: {num_weeks}")

    print("\nOutput shapes:")
    print(f"  counts_daily.csv:           {daily_df.shape}")
    print(f"  counts_weekly.csv:          {weekly_df.shape}")
    print(f"  counts_weekly_by_age.csv:   {weekly_by_age_df.shape}")
    print(f"  counts_district_weekly.csv: {district_weekly_df.shape}")

    print("\nSaved files:")
    for filename, path in saved.items():
        print(f"  {path}")


if __name__ == "__main__":
    main()
