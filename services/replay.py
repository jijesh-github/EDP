import numpy as np
import pandas as pd


def alert_episodes(
    alert_dates,
    max_gap: int = 7,
) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    """Group consecutive alert dates separated by <= max_gap days into episodes."""
    if len(alert_dates) == 0:
        return []

    # Sort unique dates so repeated entries do not create duplicate or reversed ranges.
    sorted_dates = sorted({pd.Timestamp(d).normalize() for d in alert_dates})

    episodes: list[tuple[pd.Timestamp, pd.Timestamp]] = []
    ep_start = sorted_dates[0]
    ep_end = sorted_dates[0]

    for current in sorted_dates[1:]:
        # Merge alerts close in time into one episode so a single prolonged surge
        # is not double-counted as many separate false alarms.
        if (current - ep_end).days <= max_gap:
            ep_end = current
        else:
            episodes.append((ep_start, ep_end))
            ep_start = current
            ep_end = current

    episodes.append((ep_start, ep_end))
    return episodes


def qualifies(outbreak_row, unit: str) -> bool:
    """Return True if an alert in `unit` can count for this outbreak row."""
    # District-level alerts cover all wards, and "ALL" outbreaks cover every ward.
    if unit == "DIST":
        return True

    affected = str(outbreak_row["affected_area_codes"]).strip()
    if affected.upper() == "ALL":
        return True

    affected_set = {code.strip() for code in affected.split(";") if code.strip()}
    return unit in affected_set


def score_replay(
    alerts: pd.DataFrame,
    outbreaks: pd.DataFrame,
    n_days: int,
    buffer_days: int = 7,
) -> tuple[pd.DataFrame, dict]:
    """Score detector alerts against historical outbreak windows."""
    # Normalise dates to midnight timestamps so boundary comparisons are exact.
    alerts_work = alerts.copy()
    if not alerts_work.empty:
        alerts_work["date"] = pd.to_datetime(alerts_work["date"]).dt.normalize()
        alerts_work = alerts_work[alerts_work["alert"].astype(bool)]

    obs = outbreaks.copy()
    obs["start_date"] = pd.to_datetime(obs["start_date"]).dt.normalize()
    obs["end_date"] = pd.to_datetime(obs["end_date"]).dt.normalize()
    obs["recognition_date"] = pd.to_datetime(
        obs["recognition_date"], errors="coerce"
    ).dt.normalize()

    # Step 1: check each outbreak for its earliest qualifying alert in [start, end].
    per_outbreak_rows = []
    for _, ob in obs.iterrows():
        same_syn = alerts_work[alerts_work["syndrome"] == ob["syndrome"]]
        if not same_syn.empty:
            in_window = same_syn[
                (same_syn["date"] >= ob["start_date"])
                & (same_syn["date"] <= ob["end_date"])
            ]
            qualifying = in_window[
                in_window["unit"].apply(lambda u: qualifies(ob, u))
            ]
        else:
            qualifying = same_syn

        detected = not qualifying.empty
        first_alert_date = qualifying["date"].min() if detected else pd.NaT

        # Lead time is positive when the detector fires before manual recognition.
        # Leave blank (NaN) for undetected outbreaks or ongoing ones without recognition_date.
        if detected and pd.notna(ob["recognition_date"]):
            lead_days = float((ob["recognition_date"] - first_alert_date).days)
        else:
            lead_days = np.nan

        per_outbreak_rows.append(
            {
                "outbreak_id": ob["outbreak_id"],
                "syndrome": ob["syndrome"],
                "disease": ob.get("disease", ""),
                "status": ob.get("status", ""),
                "start_date": ob["start_date"],
                "end_date": ob["end_date"],
                "recognition_date": ob["recognition_date"],
                "detected": detected,
                "first_alert_date": first_alert_date,
                "lead_days": lead_days,
            }
        )

    per_outbreak_df = pd.DataFrame(per_outbreak_rows)

    # Step 2: count alert episodes that do not overlap any qualifying outbreak window
    # [start_date, end_date + buffer_days]. The buffer tolerates short post-outbreak tails.
    false_episodes = 0
    buffer = pd.Timedelta(days=buffer_days)

    if not alerts_work.empty:
        for (syndrome, unit), group in alerts_work.groupby(["syndrome", "unit"]):
            episodes = alert_episodes(group["date"], max_gap=7)

            # Collect matching outbreak windows once per (syndrome, unit).
            windows = []
            for _, ob in obs[obs["syndrome"] == syndrome].iterrows():
                if qualifies(ob, unit):
                    windows.append((ob["start_date"], ob["end_date"] + buffer))

            for ep_start, ep_end in episodes:
                overlaps = any(
                    ep_start <= win_end and ep_end >= win_start
                    for win_start, win_end in windows
                )
                if not overlaps:
                    false_episodes += 1

    # Step 3: aggregate detection rate, lead-time statistics, and false-alarm rate.
    outbreaks_total = len(per_outbreak_df)
    outbreaks_detected = int(per_outbreak_df["detected"].sum()) if outbreaks_total else 0
    detection_rate = (
        outbreaks_detected / outbreaks_total if outbreaks_total else 0.0
    )

    valid_leads = per_outbreak_df.loc[
        per_outbreak_df["detected"] & per_outbreak_df["lead_days"].notna(),
        "lead_days",
    ]
    if not valid_leads.empty:
        median_lead_days = float(valid_leads.median())
        mean_lead_days = float(valid_leads.mean())
        share_warned_earlier = float((valid_leads > 0).mean())
    else:
        median_lead_days = np.nan
        mean_lead_days = np.nan
        share_warned_earlier = np.nan

    # Use 30.44 average days per month to report false-alarm burden consistently.
    months = n_days / 30.44 if n_days > 0 else 0.0
    false_alerts_per_month = false_episodes / months if months > 0 else 0.0

    summary = {
        "outbreaks_detected": outbreaks_detected,
        "outbreaks_total": outbreaks_total,
        "detection_rate": detection_rate,
        "median_lead_days": median_lead_days,
        "mean_lead_days": mean_lead_days,
        "share_warned_earlier": share_warned_earlier,
        "false_episodes": false_episodes,
        "false_alerts_per_month": false_alerts_per_month,
    }

    return per_outbreak_df, summary


def score_replay_v2(
    alerts: pd.DataFrame,
    outbreaks: pd.DataFrame,
    daily_index,
    warmup_days: int = 56,
    buffer_days: int = 7,
    units_run: list[tuple[str, str]] | None = None,
) -> tuple[pd.DataFrame, dict]:
    """Score alerts from eval_start onward, excluding warm-up outbreaks from metrics."""
    # Establish the evaluation calendar so every detector shares the same start date
    # and denominator regardless of its internal warm-up length.
    dates_idx = (
        pd.DatetimeIndex(pd.to_datetime(daily_index)).normalize().sort_values().unique()
    )
    if warmup_days >= len(dates_idx):
        raise ValueError("warmup_days must be smaller than the length of daily_index")

    eval_start = dates_idx[warmup_days]
    eval_dates = dates_idx[warmup_days:]
    n_eval_days = len(eval_dates)

    # Normalise alerts and drop anything before eval_start so warm-up noise never counts.
    alerts_work = alerts.copy()
    if not alerts_work.empty:
        alerts_work["date"] = pd.to_datetime(alerts_work["date"]).dt.normalize()
        alerts_work = alerts_work[alerts_work["alert"].astype(bool)]
        alerts_eval = alerts_work[alerts_work["date"] >= eval_start].copy()
    else:
        alerts_eval = pd.DataFrame(columns=["date", "syndrome", "unit", "alert"])

    obs = outbreaks.copy()
    obs["start_date"] = pd.to_datetime(obs["start_date"]).dt.normalize()
    obs["end_date"] = pd.to_datetime(obs["end_date"]).dt.normalize()
    obs["recognition_date"] = pd.to_datetime(
        obs["recognition_date"], errors="coerce"
    ).dt.normalize()

    # Separate outbreaks that started before eval_start; they are excluded from
    # detection/lead stats, yet their windows still protect against false alarms.
    excluded_in_warmup = obs.loc[obs["start_date"] < eval_start, "outbreak_id"].tolist()
    eval_obs = obs[obs["start_date"] >= eval_start].copy()

    # Step 1: evaluate detection and lead time on post-warmup outbreaks only.
    per_outbreak_rows = []
    for _, ob in eval_obs.iterrows():
        same_syn = alerts_eval[alerts_eval["syndrome"] == ob["syndrome"]]
        if not same_syn.empty:
            in_window = same_syn[
                (same_syn["date"] >= ob["start_date"])
                & (same_syn["date"] <= ob["end_date"])
            ]
            qualifying = in_window[
                in_window["unit"].apply(lambda u: qualifies(ob, u))
            ]
        else:
            qualifying = same_syn

        detected = not qualifying.empty
        first_alert_date = qualifying["date"].min() if detected else pd.NaT

        if detected and pd.notna(ob["recognition_date"]):
            lead_days = float((ob["recognition_date"] - first_alert_date).days)
        else:
            lead_days = np.nan

        per_outbreak_rows.append(
            {
                "outbreak_id": ob["outbreak_id"],
                "syndrome": ob["syndrome"],
                "disease": ob.get("disease", ""),
                "status": ob.get("status", ""),
                "start_date": ob["start_date"],
                "end_date": ob["end_date"],
                "recognition_date": ob["recognition_date"],
                "detected": detected,
                "first_alert_date": first_alert_date,
                "lead_days": lead_days,
            }
        )

    per_outbreak_df = pd.DataFrame(
        per_outbreak_rows,
        columns=[
            "outbreak_id",
            "syndrome",
            "disease",
            "status",
            "start_date",
            "end_date",
            "recognition_date",
            "detected",
            "first_alert_date",
            "lead_days",
        ],
    )

    # Step 2: count false episodes using ALL outbreak windows (including warm-up ones).
    buffer = pd.Timedelta(days=buffer_days)
    false_episodes = 0

    def _qualifying_windows(syndrome: str, unit: str) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
        windows = []
        for _, ob in obs[obs["syndrome"] == syndrome].iterrows():
            if qualifies(ob, unit):
                windows.append((ob["start_date"], ob["end_date"] + buffer))
        return windows

    if not alerts_eval.empty:
        for (syndrome, unit), group in alerts_eval.groupby(["syndrome", "unit"]):
            episodes = alert_episodes(group["date"], max_gap=7)
            windows = _qualifying_windows(syndrome, unit)
            for ep_start, ep_end in episodes:
                overlaps = any(
                    ep_start <= win_end and ep_end >= win_start
                    for win_start, win_end in windows
                )
                if not overlaps:
                    false_episodes += 1

    # Step 3: compute false-alert day rate over all evaluated (syndrome, unit) pairs.
    # Passing units_run explicitly ensures quiet units with zero alerts still count
    # in the normal unit-days denominator.
    if units_run is not None:
        evaluated_units = list(dict.fromkeys(units_run))
    elif not alerts_work.empty:
        evaluated_units = list(
            dict.fromkeys(zip(alerts_work["syndrome"], alerts_work["unit"]))
        )
    else:
        evaluated_units = list(
            dict.fromkeys((syn, "DIST") for syn in obs["syndrome"].unique())
        )

    eval_alert_dates_by_unit: dict[tuple[str, str], set[pd.Timestamp]] = {}
    if not alerts_eval.empty:
        for key, group in alerts_eval.groupby(["syndrome", "unit"]):
            eval_alert_dates_by_unit[(str(key[0]), str(key[1]))] = set(group["date"])

    total_normal_unit_days = 0
    total_false_alert_days = 0

    for syndrome, unit in evaluated_units:
        windows = _qualifying_windows(syndrome, unit)
        in_window_mask = np.zeros(n_eval_days, dtype=bool)
        for win_start, win_end in windows:
            in_window_mask |= (eval_dates >= win_start) & (eval_dates <= win_end)

        normal_dates = set(eval_dates[~in_window_mask])
        total_normal_unit_days += len(normal_dates)

        unit_alert_dates = eval_alert_dates_by_unit.get((str(syndrome), str(unit)), set())
        total_false_alert_days += len(unit_alert_dates & normal_dates)

    false_alert_day_rate_pct = (
        100.0 * total_false_alert_days / total_normal_unit_days
        if total_normal_unit_days > 0
        else 0.0
    )

    # Step 4: aggregate detection, lead-time, and false-alert summary statistics.
    outbreaks_total = len(per_outbreak_df)
    outbreaks_detected = int(per_outbreak_df["detected"].sum()) if outbreaks_total else 0
    detection_rate = outbreaks_detected / outbreaks_total if outbreaks_total else 0.0

    valid_leads = per_outbreak_df.loc[
        per_outbreak_df["detected"] & per_outbreak_df["lead_days"].notna(),
        "lead_days",
    ]
    if not valid_leads.empty:
        median_lead_days = float(valid_leads.median())
        mean_lead_days = float(valid_leads.mean())
        min_lead_days = float(valid_leads.min())
        share_warned_earlier = float((valid_leads > 0).mean())
    else:
        median_lead_days = np.nan
        mean_lead_days = np.nan
        min_lead_days = np.nan
        share_warned_earlier = np.nan

    months = n_eval_days / 30.44 if n_eval_days > 0 else 0.0
    false_alerts_per_month = false_episodes / months if months > 0 else 0.0

    summary = {
        "eval_start": str(eval_start.date()),
        "n_eval_days": n_eval_days,
        "excluded_in_warmup": excluded_in_warmup,
        "outbreaks_detected": outbreaks_detected,
        "outbreaks_total": outbreaks_total,
        "detection_rate": detection_rate,
        "median_lead_days": median_lead_days,
        "mean_lead_days": mean_lead_days,
        "min_lead_days": min_lead_days,
        "share_warned_earlier": share_warned_earlier,
        "false_episodes": false_episodes,
        "false_alerts_per_month": false_alerts_per_month,
        "false_alert_day_rate_pct": false_alert_day_rate_pct,
    }

    return per_outbreak_df, summary
