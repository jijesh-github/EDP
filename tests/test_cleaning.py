import pandas as pd

from services.cleaning import clean_visits


def test_clean_visits():
    # Build a small dataset that covers duplicates, invalid areas, and age boundaries.
    raw = pd.DataFrame(
        [
            {
                "record_id": "R1",
                "patient_hash": "P1",
                "visit_date": "2026-01-10",
                "area_code": "W01",
                "age": 4,
                "diagnosis_code": "A01",
            },
            {
                # Same visit as R1 except record_id and patient_hash differ.
                "record_id": "R2",
                "patient_hash": "P2",
                "visit_date": "2026-01-10",
                "area_code": "W01",
                "age": 4,
                "diagnosis_code": "A01",
            },
            {
                "record_id": "R3",
                "patient_hash": "P3",
                "visit_date": "2026-01-11",
                "area_code": "W13",
                "age": 5,
                "diagnosis_code": "A02",
            },
            {
                "record_id": "R4",
                "patient_hash": "P4",
                "visit_date": "2026-01-12",
                "area_code": "",
                "age": 44,
                "diagnosis_code": "A03",
            },
            {
                "record_id": "R5",
                "patient_hash": "P5",
                "visit_date": "2026-01-13",
                "area_code": "W06",
                "age": 45,
                "diagnosis_code": "A04",
            },
            {
                "record_id": "R6",
                "patient_hash": "P6",
                "visit_date": "2026-01-14",
                "area_code": "W12",
                "age": 65,
                "diagnosis_code": "A05",
            },
        ]
    )

    # Keep a snapshot of the original data to confirm clean_visits never mutates it.
    original_snapshot = raw.copy(deep=True)

    cleaned, report = clean_visits(raw)

    # Confirm the exact duplicate was removed while keeping the first copy (R1).
    assert list(cleaned["record_id"]) == ["R1", "R3", "R4", "R5", "R6"]

    # Confirm visit_date was converted to a datetime column.
    assert pd.api.types.is_datetime64_any_dtype(cleaned["visit_date"])

    # Confirm out-of-range ("W13") and blank ("") area codes become "UNK" without dropping rows.
    assert list(cleaned["area_code"]) == ["W01", "UNK", "UNK", "W06", "W12"]

    # Confirm boundary ages map to the right groups and are stored as strings.
    assert list(cleaned["age_group"]) == ["0-4", "5-14", "15-44", "45-64", "65+"]
    assert pd.api.types.is_string_dtype(cleaned["age_group"])

    # Confirm summary counts match the input and cleaning operations.
    assert report == {
        "rows_in": 6,
        "duplicates_removed": 1,
        "invalid_area": 2,
        "rows_out": 5,
    }

    # Confirm the caller's original DataFrame is completely unchanged.
    pd.testing.assert_frame_equal(raw, original_snapshot)
