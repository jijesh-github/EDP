"""
make_figures.py  -  figures for the paper (run from the project root).

    python make_figures.py            # Figure A for OB04 and Figure B
    python make_figures.py OB08       # Figure A for another outbreak

Needs: pip install matplotlib
Reads:  results/counts_daily.csv, outbreak_records.csv, results/comparison_per_outbreak.csv
Writes: figures/fig_outbreak_example.png, figures/fig_lead_times.png  (300 dpi)
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")                       # draw to files, no window needed
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from services.nb_model import detect_nb_cusum   # the model you already built

# ---- look: IEEE-style, small serif text, colour-blind-safe colours (Okabe-Ito) ----
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 8, "axes.labelsize": 8, "legend.fontsize": 6.5,
    "xtick.labelsize": 7, "ytick.labelsize": 7,
    "axes.grid": True, "grid.alpha": 0.25, "grid.linewidth": 0.4,
    "axes.spines.top": False, "axes.spines.right": False,
})
BLUE, ORANGE, GREEN, RED, GREY = "#0072B2", "#E69F00", "#009E73", "#D55E00", "#8c8c8c"
PROJECT_ROOT = Path(__file__).resolve().parent
RESULTS_DIR = PROJECT_ROOT / "results"
FIGURES_DIR = PROJECT_ROOT / "figures"
DAILY_COUNTS_PATH = RESULTS_DIR / "counts_daily.csv"
COMPARISON_PATH = RESULTS_DIR / "comparison_per_outbreak.csv"
OUTBREAKS_PATH = PROJECT_ROOT / "outbreak_records.csv"
FIG_A_PATH = FIGURES_DIR / "fig_outbreak_example.png"
FIG_B_PATH = FIGURES_DIR / "fig_lead_times.png"


def district_series(syndrome):
    """Daily district count = sum of the 12 wards (WHY: detection runs at district level)."""
    d = pd.read_csv(DAILY_COUNTS_PATH, parse_dates=["visit_date"])
    d = d[(d["syndrome"] == syndrome) & (d["area_code"] != "UNK")]
    s = d.groupby("visit_date")["cases"].sum()
    full = pd.date_range(s.index.min(), s.index.max(), freq="D")
    return s.reindex(full, fill_value=0).astype(float)      # missing day = zero cases


def figure_a(outbreak_id):
    ob = pd.read_csv(OUTBREAKS_PATH, parse_dates=["start_date", "end_date", "recognition_date"])
    row = ob[ob["outbreak_id"] == outbreak_id].iloc[0]
    y = district_series(row["syndrome"])
    res = detect_nb_cusum(y)                                  # observed, expected, alert (past data only)

    lo = row["start_date"] - pd.Timedelta(days=60)
    hi = min(row["end_date"] + pd.Timedelta(days=14), y.index.max())
    w = res.loc[lo:hi]
    ma_obs = res["observed"].rolling(7, min_periods=1).mean().loc[lo:hi]    # 7-day average hides weekday swings
    ma_exp = res["expected"].rolling(7, min_periods=1).mean().loc[lo:hi]

    fig, ax = plt.subplots(figsize=(3.5, 2.4))
    ax.axvspan(row["start_date"], row["end_date"], color=ORANGE, alpha=0.15, lw=0, label="Outbreak window")
    ax.plot(w.index, w["observed"], color=GREY, lw=0.5, alpha=0.8, label="Observed (daily)")
    ax.plot(ma_obs.index, ma_obs, color=BLUE, lw=1.3, label="Observed (7-day mean)")
    ax.plot(ma_exp.index, ma_exp, color="black", lw=1.0, ls="--", label="Expected (7-day mean)")

    inside = w.loc[row["start_date"]:row["end_date"]]
    first = inside.index[inside["alert"].astype(bool)].min() if inside["alert"].astype(bool).any() else None
    ytop = ax.get_ylim()[1]
    if first is not None:
        ax.axvline(first, color=GREEN, lw=1.2)
        ax.text(first, ytop * 0.97, " first alert", color=GREEN, fontsize=6.5, va="top", ha="right", rotation=90)
    if pd.notna(row["recognition_date"]):
        ax.axvline(row["recognition_date"], color=RED, lw=1.2, ls=":")
        ax.text(row["recognition_date"], ytop * 0.97, " official\n recognition", color=RED, fontsize=6.5,
                va="top", ha="left")
    ax.set_xlabel("Date")
    ax.set_ylabel(f"{row['syndrome']} cases per day")
    ax.legend(loc="upper left", frameon=False, bbox_to_anchor=(0.0, 0.80))
    ax.xaxis.set_major_locator(mdates.MonthLocator())           # one tick per month keeps labels readable
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    fig.autofmt_xdate(rotation=30, ha="right")
    fig.tight_layout()
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_A_PATH, dpi=300)
    plt.close(fig)
    if first is not None and pd.notna(row["recognition_date"]):
        print(f"{outbreak_id}: first alert {first.date()}, recognition {row['recognition_date'].date()}, "
              f"lead time {(row['recognition_date'] - first).days} days")


def figure_b():
    t = pd.read_csv(COMPARISON_PATH)
    if "config" in t.columns and "lead_days" in t.columns:     # long format -> wide
        t = t.pivot_table(index=["outbreak_id", "disease"], columns="config", values="lead_days").reset_index()
    ob = pd.read_csv(OUTBREAKS_PATH)[["outbreak_id", "syndrome", "disease"]]
    t = t.drop(columns=[c for c in ("syndrome", "disease") if c in t.columns])
    t = t.merge(ob, on="outbreak_id", how="left")          # WHY: guarantees syndrome and disease are present
    names = {"ward_rule_48_wards": "Ward rule (wards)", "ears_c2_4_district": "EARS C2 (district)",
             "ears_c2_48_wards_plus_4_dist": "EARS C2 (wards + district)", "nb_cusum_4_district": "NB + CUSUM (district)"}
    cols = [c for c in names if c in t.columns] or [c for c in t.columns if c not in
                                                     ("outbreak_id", "syndrome", "disease", "status")]
    t = t[t[cols].notna().any(axis=1)].reset_index(drop=True)     # drop ongoing / undetected outbreaks
    colours = [GREY, ORANGE, GREEN, BLUE]
    x = np.arange(len(t))
    wd = 0.8 / len(cols)
    fig, ax = plt.subplots(figsize=(7.0, 2.6))
    for i, c in enumerate(cols):
        xs = x + (i - (len(cols) - 1) / 2) * wd
        ax.bar(xs, t[c].fillna(0), width=wd, color=colours[i % 4], label=names.get(c, c))
        zero = t[c] == 0                                    # lead 0 = alert on the recognition day: show a diamond
        ax.plot(xs[zero], np.zeros(zero.sum()), "D", ms=2.6, color=colours[i % 4], mec="black", mew=0.4)
        for xv, v in zip(xs, t[c]):
            if pd.notna(v) and v < -10:
                ax.text(xv + wd * 0.65, v + 1.5, f"{int(v)}", ha="left", va="center", fontsize=6.5)   # label the extreme late bar
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{o}\n{s}" for o, s in zip(t["outbreak_id"], t["syndrome"])], fontsize=6.5)   # id + syndrome
    ax.set_ylabel("Lead time (days)")
    ax.set_ylim(top=ax.get_ylim()[1])
    ax.legend(ncol=4, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.18))
    fig.tight_layout()
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_B_PATH, dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    if not DAILY_COUNTS_PATH.exists():
        print(f"Missing {DAILY_COUNTS_PATH}. Run 'python run_aggregation.py' first.")
        sys.exit(0)
    if not COMPARISON_PATH.exists():
        print(f"Missing {COMPARISON_PATH}. Run 'python run_comparison.py' first.")
        sys.exit(0)
    if not OUTBREAKS_PATH.exists():
        print(f"Missing {OUTBREAKS_PATH}. Ensure outbreak_records.csv is in the project root.")
        sys.exit(0)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    figure_a(sys.argv[1] if len(sys.argv) > 1 else "OB04")
    figure_b()
    print(f"saved: {FIG_A_PATH}, {FIG_B_PATH}")
