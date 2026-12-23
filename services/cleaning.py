import pandas as pd

# Record IDs and patient hashes differ even when the same visit is entered twice.
IGNORED_DUPLICATE_COLUMNS = {"record_id", "patient_hash"}

# Only wards W01 through W12 exist in the surveillance area.
VALID_AREA_CODES = {f"W{i:02d}" for i in range(1, 13)}

# Age boundaries for standard epidemiological reporting groups (right-inclusive).
# Starting at -1 ensures age 0 is included in "0-4" without accepting negative ages.
AGE_BINS = [-1, 4, 14, 44, 64, float("inf")]
AGE_LABELS = ["0-4", "5-14", "15-44", "45-64", "65+"]


def clean_visits(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    """Clean visit records without mutating the input DataFrame."""
    # Work on a copy so the caller's raw DataFrame stays untouched.
    cleaned = df.copy()
    rows_in = len(cleaned)

    # Remove repeated entries of the same visit while ignoring IDs that vary per row.
    dedupe_columns = [
        col for col in cleaned.columns if col not in IGNORED_DUPLICATE_COLUMNS
    ]
    cleaned = cleaned.drop_duplicates(subset=dedupe_columns, keep="first").reset_index(
        drop=True
    )
    duplicates_removed = rows_in - len(cleaned)

    # Parse dates into datetime values so later time-based analysis works reliably.
    # Unparseable values become NaT instead of crashing the upload.
    cleaned["visit_date"] = pd.to_datetime(cleaned["visit_date"], errors="coerce")

    # Standardize ward codes so missing or out-of-range values are tracked as "UNK"
    # rather than silently dropped from visit totals.
    area_codes = cleaned["area_code"].astype("string").str.strip().str.upper()
    is_valid_area = area_codes.isin(VALID_AREA_CODES).fillna(False)
    invalid_area = int((~is_valid_area).sum())
    cleaned["area_code"] = area_codes.where(is_valid_area, "UNK").astype("string")

    # Group numeric ages into standard bands as plain strings so exports and JSON
    # responses do not carry pandas Categorical metadata.
    numeric_age = pd.to_numeric(cleaned["age"], errors="coerce")
    cleaned["age_group"] = pd.cut(
        numeric_age,
        bins=AGE_BINS,
        labels=AGE_LABELS,
    ).astype("string")

    # Summarize what changed so the API can report data quality for each upload.
    report = {
        "rows_in": rows_in,
        "duplicates_removed": duplicates_removed,
        "invalid_area": invalid_area,
        "rows_out": len(cleaned),
    }

    return cleaned, report
