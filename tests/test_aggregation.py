import pandas as pd

from services.aggregation import (
    build_daily_counts,
    build_district_counts,
    build_weekly_by_age,
    build_weekly_counts,
)


def _sample_mapped_df() -> pd.DataFrame:
    """Tiny mapped dataset spanning two weeks, including a gap day, UNK ward, and NONE row."""
    return pd.DataFrame(
        [
            {
                # Wednesday, 2026-01-07 (week starting Monday 2026-01-05)
                "record_id": "R1",
                "visit_date": pd.Timestamp("2026-01-07"),
                "facility_id": "F1",
                "area_code": "W01",
                "age_group": "15-44",
                "system": "Allopathic",
                "syndrome": "AFIR",
            },
            {
                # Same day and ward, different syndrome
                "record_id": "R2",
                "visit_date": pd.Timestamp("2026-01-07"),
                "facility_id": "F1",
                "area_code": "W01",
                "age_group": "45-64",
                "system": "Ayurveda",
                "syndrome": "ILI",
            },
            {
                # UNK ward should be excluded from ward tables, included in district tables
                "record_id": "R3",
                "visit_date": pd.Timestamp("2026-01-08"),
                "facility_id": "F2",
                "area_code": "UNK",
                "age_group": "5-14",
                "system": "Allopathic",
                "syndrome": "ENTERIC",
            },
            {
                # Sunday, 2026-01-11 (still week starting Monday 2026-01-05)
                "record_id": "R4",
                "visit_date": pd.Timestamp("2026-01-11"),
                "facility_id": "F1",
                "area_code": "W12",
                "age_group": "0-4",
                "system": "Unani",
                "syndrome": "AFIH",
            },
            {
                # NONE syndrome should be ignored in all surveillance count tables
                "record_id": "R5",
                "visit_date": pd.Timestamp("2026-01-09"),
                "facility_id": "F3",
                "area_code": "W03",
                "age_group": "65+",
                "system": "Allopathic",
                "syndrome": "NONE",
            },
        ]
    )


def test_daily_counts_zero_filled_and_excludes_unk():
    # Dates run 2026-01-07 through 2026-01-11 = 5 days -> 5 * 12 * 4 = 240 rows.
    df = _sample_mapped_df()
    daily = build_daily_counts(df)

    assert len(daily) == 5 * 12 * 4
    assert "UNK" not in set(daily["area_code"])
    assert "NONE" not in set(daily["syndrome"])

    # Gap day 2026-01-10 has no visits but must still appear with cases == 0.
    gap_day = daily[daily["visit_date"] == pd.Timestamp("2026-01-10")]
    assert len(gap_day) == 12 * 4
    assert (gap_day["cases"] == 0).all()


def test_weekly_counts_monday_start_and_matches_daily_sum():
    df = _sample_mapped_df()
    daily = build_daily_counts(df)
    weekly = build_weekly_counts(df)
    weekly_age = build_weekly_by_age(df)

    # All 2026-01-07..2026-01-11 dates fall in the week starting Monday 2026-01-05.
    assert list(weekly["week_start"].unique()) == [pd.Timestamp("2026-01-05")]
    assert all(d.weekday() == 0 for d in weekly["week_start"].unique())

    # UNK is excluded from both ward-level weekly tables.
    assert "UNK" not in set(weekly["area_code"])
    assert "UNK" not in set(weekly_age["area_code"])

    # Ward-level daily and weekly totals must match (3 valid-ward tracked cases).
    assert daily["cases"].sum() == weekly["cases"].sum() == 3
    assert weekly_age["cases"].sum() == 3


def test_district_counts_include_unk_and_fill_zeros():
    df = _sample_mapped_df()
    district_daily = build_district_counts(df, freq="D")
    district_weekly = build_district_counts(df, freq="W")

    # 5 days * 4 syndromes = 20 rows; includes the UNK ENTERIC case (total = 4).
    assert len(district_daily) == 5 * 4
    assert district_daily["cases"].sum() == 4
    assert district_weekly["cases"].sum() == 4

    # Check gap day zero-filling in district daily counts.
    gap = district_daily[district_daily["date"] == pd.Timestamp("2026-01-10")]
    assert (gap["cases"] == 0).all()

    # Weekly district dates must start on Monday.
    assert list(district_weekly["date"].unique()) == [pd.Timestamp("2026-01-05")]
