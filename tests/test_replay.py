import pandas as pd

from services.replay import alert_episodes, score_replay, score_replay_v2


def test_alert_episodes_merges_and_splits():
    # 2026-01-01 and 2026-01-06 are 5 days apart (merge);
    # 2026-01-15 is 9 days after 2026-01-06 (split).
    dates = [
        pd.Timestamp("2026-01-01"),
        pd.Timestamp("2026-01-06"),
        pd.Timestamp("2026-01-15"),
    ]
    episodes = alert_episodes(dates, max_gap=7)
    assert episodes == [
        (pd.Timestamp("2026-01-01"), pd.Timestamp("2026-01-06")),
        (pd.Timestamp("2026-01-15"), pd.Timestamp("2026-01-15")),
    ]


def test_score_replay_detection_lead_false_and_ongoing():
    outbreaks = pd.DataFrame(
        [
            {
                "outbreak_id": "OB1",
                "syndrome": "AFIR",
                "disease": "Dengue",
                "affected_area_codes": "W01;W02",
                "start_date": pd.Timestamp("2026-02-01"),
                "end_date": pd.Timestamp("2026-02-20"),
                "recognition_date": pd.Timestamp("2026-02-10"),
                "status": "Past",
            },
            {
                # Ongoing outbreak with blank recognition_date -> blank (NaN) lead_days.
                "outbreak_id": "OB2",
                "syndrome": "ILI",
                "disease": "Flu (ongoing)",
                "affected_area_codes": "ALL",
                "start_date": pd.Timestamp("2026-04-01"),
                "end_date": pd.Timestamp("2026-04-30"),
                "recognition_date": pd.NaT,
                "status": "Ongoing",
            },
        ]
    )

    alerts = pd.DataFrame(
        [
            # Inside OB1 window in qualifying ward W01 -> lead_days = 2026-02-10 - 2026-02-05 = 5.
            {
                "date": pd.Timestamp("2026-02-05"),
                "syndrome": "AFIR",
                "unit": "W01",
                "alert": True,
            },
            # Inside OB2 window (ALL qualifies W05) -> detected, lead_days must be NaN.
            {
                "date": pd.Timestamp("2026-04-05"),
                "syndrome": "ILI",
                "unit": "W05",
                "alert": True,
            },
            # Far from every outbreak -> 1 false episode.
            {
                "date": pd.Timestamp("2026-06-15"),
                "syndrome": "AFIR",
                "unit": "W01",
                "alert": True,
            },
        ]
    )

    per_ob, summary = score_replay(alerts, outbreaks, n_days=200, buffer_days=7)

    ob1 = per_ob[per_ob["outbreak_id"] == "OB1"].iloc[0]
    assert bool(ob1["detected"]) is True
    assert ob1["first_alert_date"] == pd.Timestamp("2026-02-05")
    assert ob1["lead_days"] == 5

    ob2 = per_ob[per_ob["outbreak_id"] == "OB2"].iloc[0]
    assert bool(ob2["detected"]) is True
    assert pd.isna(ob2["lead_days"])

    assert summary["outbreaks_detected"] == 2
    assert summary["outbreaks_total"] == 2
    assert summary["detection_rate"] == 1.0
    assert summary["median_lead_days"] == 5.0
    assert summary["mean_lead_days"] == 5.0
    assert summary["share_warned_earlier"] == 1.0
    assert summary["false_episodes"] == 1


def test_score_replay_v2_warmup_exclusion_and_ignored_alerts():
    # 20 daily dates: eval_start = index 5 (2026-01-06).
    daily_index = pd.date_range("2026-01-01", periods=20, freq="D")

    outbreaks = pd.DataFrame(
        [
            {
                # Starts before eval_start (2026-01-03 < 2026-01-06) -> excluded.
                "outbreak_id": "OB_WARM",
                "syndrome": "ILI",
                "disease": "Flu",
                "affected_area_codes": "ALL",
                "start_date": pd.Timestamp("2026-01-03"),
                "end_date": pd.Timestamp("2026-01-08"),
                "recognition_date": pd.Timestamp("2026-01-05"),
                "status": "Past",
            },
            {
                # Starts after eval_start -> evaluated.
                "outbreak_id": "OB_EVAL",
                "syndrome": "AFIR",
                "disease": "Dengue",
                "affected_area_codes": "W01",
                "start_date": pd.Timestamp("2026-01-10"),
                "end_date": pd.Timestamp("2026-01-12"),
                "recognition_date": pd.Timestamp("2026-01-12"),
                "status": "Past",
            },
        ]
    )

    alerts = pd.DataFrame(
        [
            # Alert before eval_start must be completely ignored.
            {"date": pd.Timestamp("2026-01-02"), "syndrome": "AFIR", "unit": "W01", "alert": True},
            # Alert inside OB_EVAL window.
            {"date": pd.Timestamp("2026-01-10"), "syndrome": "AFIR", "unit": "W01", "alert": True},
        ]
    )

    per_ob, summary = score_replay_v2(
        alerts, outbreaks, daily_index, warmup_days=5, buffer_days=2,
        units_run=[("ILI", "DIST"), ("AFIR", "W01")],
    )

    assert summary["excluded_in_warmup"] == ["OB_WARM"]
    assert list(per_ob["outbreak_id"]) == ["OB_EVAL"]
    assert summary["outbreaks_detected"] == 1
    assert summary["outbreaks_total"] == 1
    assert summary["false_episodes"] == 0
    assert summary["false_alert_day_rate_pct"] == 0.0


def test_score_replay_v2_false_alert_day_rate_extremes():
    # 10 daily dates; eval_start = index 2 (2026-01-03); 8 evaluated days.
    daily_index = pd.date_range("2026-01-01", periods=10, freq="D")
    outbreaks = pd.DataFrame(
        [
            {
                "outbreak_id": "OB1",
                "syndrome": "ILI",
                "disease": "Flu",
                "affected_area_codes": "ALL",
                "start_date": pd.Timestamp("2026-01-04"),
                "end_date": pd.Timestamp("2026-01-05"),
                "recognition_date": pd.Timestamp("2026-01-05"),
                "status": "Past",
            }
        ]
    )

    # Zero alerts -> false_alert_day_rate_pct must be 0.0.
    empty_alerts = pd.DataFrame(columns=["date", "syndrome", "unit", "alert"])
    _, summary_zero = score_replay_v2(
        empty_alerts, outbreaks, daily_index, warmup_days=2, buffer_days=1,
        units_run=[("ILI", "DIST")],
    )
    assert summary_zero["false_alert_day_rate_pct"] == 0.0

    # Alert on every evaluated day -> every normal day alerts -> 100.0%.
    all_alerts = pd.DataFrame(
        [{"date": d, "syndrome": "ILI", "unit": "DIST", "alert": True} for d in daily_index[2:]]
    )
    _, summary_all = score_replay_v2(
        all_alerts, outbreaks, daily_index, warmup_days=2, buffer_days=1,
        units_run=[("ILI", "DIST")],
    )
    assert summary_all["false_alert_day_rate_pct"] == 100.0


def test_score_replay_v2_min_lead_and_share_warned_earlier():
    # Two evaluated outbreaks: OB1 warned 4 days early (+4), OB2 warned 2 days late (-2).
    daily_index = pd.date_range("2026-01-01", periods=30, freq="D")
    outbreaks = pd.DataFrame(
        [
            {
                "outbreak_id": "OB1",
                "syndrome": "AFIR",
                "disease": "Dengue",
                "affected_area_codes": "W01",
                "start_date": pd.Timestamp("2026-01-05"),
                "end_date": pd.Timestamp("2026-01-15"),
                "recognition_date": pd.Timestamp("2026-01-10"),
                "status": "Past",
            },
            {
                "outbreak_id": "OB2",
                "syndrome": "ENTERIC",
                "disease": "Cholera",
                "affected_area_codes": "W02",
                "start_date": pd.Timestamp("2026-01-10"),
                "end_date": pd.Timestamp("2026-01-20"),
                "recognition_date": pd.Timestamp("2026-01-12"),
                "status": "Past",
            },
        ]
    )
    alerts = pd.DataFrame(
        [
            # OB1: 2026-01-10 - 2026-01-06 = +4 days.
            {"date": pd.Timestamp("2026-01-06"), "syndrome": "AFIR", "unit": "W01", "alert": True},
            # OB2: 2026-01-12 - 2026-01-14 = -2 days.
            {"date": pd.Timestamp("2026-01-14"), "syndrome": "ENTERIC", "unit": "W02", "alert": True},
        ]
    )

    _, summary = score_replay_v2(
        alerts, outbreaks, daily_index, warmup_days=2, buffer_days=2,
        units_run=[("AFIR", "W01"), ("ENTERIC", "W02")],
    )

    assert summary["min_lead_days"] == -2.0
    assert summary["mean_lead_days"] == 1.0
    assert summary["median_lead_days"] == 1.0
    assert summary["share_warned_earlier"] == 0.5
