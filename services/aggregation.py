from pathlib import Path

import pandas as pd

from services.classifier import map_with_classifier
from services.mapping import map_syndromes

# Fixed surveillance dimensions used across all aggregated output tables.
SYNDROMES = ["AFIR", "AFIH", "ENTERIC", "ILI"]
WARDS = [f"W{i:02d}" for i in range(1, 13)]
PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = PROJECT_ROOT / "results"

# Keep only the columns needed for surveillance aggregation and reporting.
MAPPED_COLUMNS = [
    "record_id",
    "visit_date",
    "facility_id",
    "area_code",
    "age_group",
    "system",
    "syndrome",
]


def _monday_week_start(dates: pd.Series) -> pd.Series:
    """Convert dates to the Monday (00:00) of their week using W-SUN periods."""
    # W-SUN weeks end on Sunday, so start_time is always that week's Monday.
    return dates.dt.to_period("W-SUN").dt.start_time


def run_mapping(clean_df: pd.DataFrame, model) -> pd.DataFrame:
    """Apply rules and the fallback classifier, returning core mapped columns."""
    # Run deterministic rules first so the classifier only handles uncertain rows.
    with_rules = map_syndromes(clean_df)
    with_syndrome = map_with_classifier(with_rules, model)
    return with_syndrome[MAPPED_COLUMNS].copy()


def build_daily_counts(
    mapped_df: pd.DataFrame,
    start=None,
    end=None,
) -> pd.DataFrame:
    """Count daily ward-level cases with zeros filled for every date, ward, and syndrome."""
    dates = pd.to_datetime(mapped_df["visit_date"], errors="coerce").dt.normalize()
    valid_dates = dates.dropna()

    # Determine the full reporting window so quiet start/end days are not lost.
    start_date = (
        pd.Timestamp(start).normalize() if start is not None else valid_dates.min()
    )
    end_date = (
        pd.Timestamp(end).normalize() if end is not None else valid_dates.max()
    )

    if pd.isna(start_date) or pd.isna(end_date) or start_date > end_date:
        return pd.DataFrame(columns=["visit_date", "area_code", "syndrome", "cases"])

    # Keep only tracked syndromes, known wards W01-W12, and rows inside the window.
    work = mapped_df.copy()
    work["visit_date"] = dates
    filtered = work[
        work["syndrome"].isin(SYNDROMES)
        & work["area_code"].isin(WARDS)
        & work["visit_date"].between(start_date, end_date)
    ]

    grouped = (
        filtered.groupby(["visit_date", "area_code", "syndrome"], observed=True)
        .size()
    )

    # Zero-fill the full date x ward x syndrome grid so missing days explicitly
    # record 0 cases instead of disappearing from outbreak baselines and charts.
    all_days = pd.date_range(start_date, end_date, freq="D")
    full_grid = pd.MultiIndex.from_product(
        [all_days, WARDS, SYNDROMES],
        names=["visit_date", "area_code", "syndrome"],
    )
    daily = grouped.reindex(full_grid, fill_value=0).reset_index(name="cases")
    daily["cases"] = daily["cases"].astype(int)
    return daily


def build_weekly_counts(mapped_df: pd.DataFrame) -> pd.DataFrame:
    """Count weekly (Monday-start) ward-level cases with full zero-filling."""
    dates = pd.to_datetime(mapped_df["visit_date"], errors="coerce").dt.normalize()
    valid_dates = dates.dropna()

    if valid_dates.empty:
        return pd.DataFrame(columns=["week_start", "area_code", "syndrome", "cases"])

    # Exclude UNK wards and NONE rows so ward totals match tracked syndromes only.
    work = mapped_df.copy()
    work["week_start"] = _monday_week_start(dates)
    filtered = work[
        work["syndrome"].isin(SYNDROMES) & work["area_code"].isin(WARDS)
    ]

    grouped = (
        filtered.groupby(["week_start", "area_code", "syndrome"], observed=True)
        .size()
    )

    # Zero-fill every Monday x ward x syndrome so rolling baselines have no gaps.
    all_weeks_series = _monday_week_start(valid_dates)
    all_weeks = pd.date_range(
        all_weeks_series.min(), all_weeks_series.max(), freq="7D"
    )
    full_grid = pd.MultiIndex.from_product(
        [all_weeks, WARDS, SYNDROMES],
        names=["week_start", "area_code", "syndrome"],
    )
    weekly = grouped.reindex(full_grid, fill_value=0).reset_index(name="cases")
    weekly["cases"] = weekly["cases"].astype(int)
    return weekly


def build_weekly_by_age(mapped_df: pd.DataFrame) -> pd.DataFrame:
    """Count weekly ward-level cases broken down by age_group (nonzero rows only)."""
    work = mapped_df.copy()
    dates = pd.to_datetime(work["visit_date"], errors="coerce").dt.normalize()
    work["week_start"] = _monday_week_start(dates)

    # Keep only tracked syndromes and known wards W01-W12.
    filtered = work[
        work["syndrome"].isin(SYNDROMES)
        & work["area_code"].isin(WARDS)
        & work["week_start"].notna()
    ]

    # Store nonzero rows only because week x ward x age x syndrome is sparse.
    grouped = (
        filtered.groupby(
            ["week_start", "area_code", "age_group", "syndrome"], observed=True
        )
        .size()
        .reset_index(name="cases")
        .sort_values(["week_start", "area_code", "age_group", "syndrome"])
        .reset_index(drop=True)
    )
    grouped["cases"] = grouped["cases"].astype(int)
    return grouped


def build_district_counts(mapped_df: pd.DataFrame, freq: str = "W") -> pd.DataFrame:
    """Count district-wide cases (including UNK wards) for daily 'D' or weekly 'W'."""
    if freq not in {"D", "W"}:
        raise ValueError("freq must be 'D' (daily) or 'W' (weekly)")

    dates = pd.to_datetime(mapped_df["visit_date"], errors="coerce").dt.normalize()
    valid_dates = dates.dropna()

    if valid_dates.empty:
        return pd.DataFrame(columns=["date", "syndrome", "cases"])

    # Convert dates to daily timestamps or Monday week starts based on freq.
    work = mapped_df.copy()
    if freq == "D":
        work["date"] = dates
        all_dates = pd.date_range(valid_dates.min(), valid_dates.max(), freq="D")
    else:
        work["date"] = _monday_week_start(dates)
        weeks = _monday_week_start(valid_dates)
        all_dates = pd.date_range(weeks.min(), weeks.max(), freq="7D")

    # Keep ALL wards here (including UNK) so district totals do not drop real patients.
    filtered = work[work["syndrome"].isin(SYNDROMES) & work["date"].notna()]
    grouped = filtered.groupby(["date", "syndrome"], observed=True).size()

    # Zero-fill every date x syndrome so quiet periods appear as 0 instead of missing.
    full_grid = pd.MultiIndex.from_product(
        [all_dates, SYNDROMES],
        names=["date", "syndrome"],
    )
    district = grouped.reindex(full_grid, fill_value=0).reset_index(name="cases")
    district["cases"] = district["cases"].astype(int)
    return district


def save_counts(
    daily_df: pd.DataFrame,
    weekly_df: pd.DataFrame,
    weekly_by_age_df: pd.DataFrame,
    district_weekly_df: pd.DataFrame,
    results_dir: str | Path = RESULTS_DIR,
) -> dict[str, Path]:
    """Save the four aggregated tables as CSV files inside results/."""
    output_dir = Path(results_dir)
    # Create results/ automatically on the first run.
    output_dir.mkdir(parents=True, exist_ok=True)

    outputs = {
        "counts_daily.csv": daily_df,
        "counts_weekly.csv": weekly_df,
        "counts_weekly_by_age.csv": weekly_by_age_df,
        "counts_district_weekly.csv": district_weekly_df,
    }

    saved_paths = {}
    for filename, df in outputs.items():
        path = output_dir / filename
        df.to_csv(path, index=False)
        saved_paths[filename] = path

    return saved_paths
