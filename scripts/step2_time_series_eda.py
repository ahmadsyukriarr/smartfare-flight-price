"""Step 2: 49-day flight fare time-series audit, EDA, and train/validation split."""

from __future__ import annotations

import json

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.stattools import acf, adfuller

from common import INR_TO_MYR, PROCESSED_DIR, RAW_DIR, ROOT

EXCHANGE_RATE_DATE = "2026-12-23"
SCRAPE_ANCHOR_DATE = pd.Timestamp("2022-02-10")
VAL_DAYS = 7
EDA_DIR = ROOT / "outputs" / "eda"
FARES = {"overall": "mean_price_rm", "economy": "economy_mean_rm", "business": "business_mean_rm"}
WEEKDAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
CHART_STYLE = {
    "figure.facecolor": "white", "axes.facecolor": "white", "axes.grid": True, "grid.alpha": 0.25,
    "axes.spines.top": False, "axes.spines.right": False, "font.size": 10,
}


def audit_dataframe(df: pd.DataFrame, name: str) -> dict:
    return {
        "file": name,
        "rows": len(df),
        "cols": df.shape[1],
        "columns": list(df.columns),
        "missing_total": int(df.isna().sum().sum()),
        "duplicate_rows": int(df.duplicated().sum()),
    }


def iso(date: pd.Timestamp) -> str:
    return date.strftime("%Y-%m-%d")


def date_axis(ax, every: int) -> None:
    ax.xaxis.set_major_locator(mdates.DayLocator(interval=every))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))


def main() -> None:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    EDA_DIR.mkdir(parents=True, exist_ok=True)

    clean_df = pd.read_csv(RAW_DIR / "Clean_Dataset.csv")
    econ_df = pd.read_csv(RAW_DIR / "economy.csv", thousands=",")
    bus_df = pd.read_csv(RAW_DIR / "business.csv", thousands=",")
    audits = {
        "clean": audit_dataframe(clean_df, "Clean_Dataset.csv"),
        "economy": audit_dataframe(econ_df, "economy.csv"),
        "business": audit_dataframe(bus_df, "business.csv"),
    }

    # Only the two raw files hold real calendar dates, so they check the dates built from days_left below.
    raw_all = pd.concat([econ_df, bus_df])
    raw_all["date_parsed"] = pd.to_datetime(raw_all["date"], dayfirst=True)
    raw_daily = raw_all.groupby("date_parsed", as_index=False).agg(
        raw_n=("price", "size"), raw_mean_inr=("price", "mean"))

    clean_df["date"] = SCRAPE_ANCHOR_DATE + pd.to_timedelta(clean_df["days_left"], unit="D")
    clean_df["price_rm"] = clean_df["price"] * INR_TO_MYR
    daily = clean_df.groupby(["date", "days_left"], as_index=False).agg(
        n_flights=("price", "size"), mean_price_inr=("price", "mean"),
        mean_price_rm=("price_rm", "mean"), median_price_rm=("price_rm", "median"))
    for cabin in ("economy", "business"):
        by_day = clean_df[clean_df["class"] == cabin.title()].groupby("date")["price_rm"]
        daily[f"n_{cabin}"] = daily["date"].map(by_day.size())
        daily[f"{cabin}_mean_rm"] = daily["date"].map(by_day.mean())
    daily["business_share"] = daily["n_business"] / daily["n_flights"]
    daily["day_index"] = np.arange(1, len(daily) + 1)
    daily["day_of_week"] = daily["date"].dt.day_name()
    daily["split"] = np.where(daily["day_index"] <= len(daily) - VAL_DAYS, "train", "val")
    daily = daily[["date", "day_index", "days_left", "day_of_week", "split", "n_flights", "n_economy", "n_business",
                   "business_share", "mean_price_inr", "mean_price_rm", "median_price_rm", "economy_mean_rm",
                   "business_mean_rm"]]
    train, val = daily[daily["split"] == "train"], daily[daily["split"] == "val"]

    daily.to_csv(PROCESSED_DIR / "daily_fares_49d.csv", index=False)
    train.to_csv(PROCESSED_DIR / "train_42d.csv", index=False)
    val.to_csv(PROCESSED_DIR / "val_7d.csv", index=False)

    against_raw = daily.merge(raw_daily, left_on="date", right_on="date_parsed", how="outer")

    # Late booking: fares at least 20% above the average for days 20 to 49, when prices are flat.
    baseline = daily[daily["days_left"] >= 20]
    base = {name: baseline[col].mean() for name, col in FARES.items()}

    def days_above(name: str) -> list[int]:
        return daily.loc[daily[FARES[name]] >= 1.2 * base[name], "days_left"].tolist()

    def peak(name: str) -> dict:
        row = daily.loc[daily[FARES[name]].idxmax()]
        return {"date": iso(row["date"]), "days_left": int(row["days_left"]),
                "mean_rm": round(float(row[FARES[name]]), 2)}

    daily_change = daily["mean_price_rm"].pct_change() * 100.0
    steepest_drop = daily.loc[daily_change.idxmin()]

    series_rm = daily.set_index("date")["mean_price_rm"]
    decomp = seasonal_decompose(series_rm, model="additive", period=7)
    acf_vals = acf(series_rm, nlags=14, fft=False)
    adf_raw = adfuller(series_rm)
    adf_diff1 = adfuller(series_rm.diff().dropna())
    dow_means = daily.groupby("day_of_week")["mean_price_rm"].mean().reindex(WEEKDAYS)
    dow_means_stable = baseline.groupby("day_of_week")["mean_price_rm"].mean().reindex(WEEKDAYS)

    summary = {
        "exchange_rate": {
            "inr_to_myr": INR_TO_MYR,
            "reference_date": EXCHANGE_RATE_DATE,
            "note": "Confirm fixed rate and date with Project Lead before W9/W12 freeze.",
        },
        "file_audits": audits,
        "date_verification": {
            "clean_days": len(daily),
            "clean_date_min": iso(daily["date"].min()),
            "clean_date_max": iso(daily["date"].max()),
            "raw_days": len(raw_daily),
            "raw_date_min": iso(raw_daily["date_parsed"].min()),
            "raw_date_max": iso(raw_daily["date_parsed"].max()),
            "exact_date_match": bool((daily["date"].values == raw_daily["date_parsed"].values).all()),
            "total_row_delta_raw_minus_clean": int((against_raw["raw_n"] - against_raw["n_flights"]).sum()),
            "max_abs_daily_mean_inr_diff": float(
                (against_raw["raw_mean_inr"] - against_raw["mean_price_inr"]).abs().max()),
        },
        "split": {
            "train_rows": len(train),
            "train_range": [iso(train["date"].min()), iso(train["date"].max())],
            "val_rows": len(val),
            "val_range": [iso(val["date"].min()), iso(val["date"].max())],
        },
        "class_mix": {
            "daily_flights_min": int(daily["n_flights"].min()),
            "daily_flights_max": int(daily["n_flights"].max()),
            "business_share_min": round(float(daily["business_share"].min()), 4),
            "business_share_max": round(float(daily["business_share"].max()), 4),
            "business_share_std": round(float(daily["business_share"].std()), 4),
            "day1_business_share": round(float(daily.loc[0, "business_share"]), 4),
            "day1_n_flights": int(daily.loc[0, "n_flights"]),
        },
        "late_booking_spike": {
            "baseline_days_left_20_49_mean_rm": {name: round(float(v), 2) for name, v in base.items()},
            "peak_overall_day": peak("overall"),
            "peak_economy_day": peak("economy"),
            "days_left_overall_ge_20pct_above_baseline": days_above("overall"),
            "days_left_economy_ge_20pct_above_baseline": days_above("economy"),
            "steepest_single_day_drop": {
                "date": iso(steepest_drop["date"]),
                "days_left": int(steepest_drop["days_left"]),
                "dod_pct_change": round(float(daily_change.min()), 2),
            },
        },
        "seasonality_and_stationarity": {
            "acf_lag1": round(float(acf_vals[1]), 4),
            "acf_lag7": round(float(acf_vals[7]), 4),
            "acf_lag14": round(float(acf_vals[14]), 4),
            "adf_raw_stat": round(float(adf_raw[0]), 4),
            "adf_raw_pvalue": round(float(adf_raw[1]), 6),
            "adf_diff1_stat": round(float(adf_diff1[0]), 4),
            "adf_diff1_pvalue": round(float(adf_diff1[1]), 6),
            "dow_mean_rm_all_49d": {k: round(float(v), 2) for k, v in dow_means.items()},
            "dow_mean_rm_stable_days20_49": {k: round(float(v), 2) for k, v in dow_means_stable.items()},
        },
    }
    (EDA_DIR / "eda_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    plt.rcParams.update(CHART_STYLE)
    val_start = val["date"].min()
    spike_end = daily.loc[daily["days_left"] == 15, "date"].iloc[0]

    fig, axes = plt.subplots(3, 1, figsize=(11, 9.5), sharex=True)
    colors = {"overall": "#1f4e79", "economy": "#2e8b57", "business": "#b22222"}
    for ax, (name, col) in zip(axes, FARES.items()):
        ax.plot(daily["date"], daily[col], marker="o", markersize=4, linewidth=2, color=colors[name])
        ax.axhline(base[name], linestyle=":", color="#666666", linewidth=1.2,
                   label=f"Days 20–49 mean: RM {base[name]:,.0f}")
        ax.axvspan(daily["date"].min(), spike_end, color="#ff9900", alpha=0.10,
                   label="Late-booking window (days_left 1–15)")
        ax.axvspan(val_start, daily["date"].max(), color="#4c72b0", alpha=0.14,
                   label="Validation holdout (last 7 days)")
        ax.axvline(val_start, linestyle="--", color="#333333", linewidth=1.2)
        ax.set_title(f"{name.title()} Daily Mean Fare (RM)", loc="left", fontweight="bold", pad=8)
        ax.set_ylabel("RM")
        ax.legend(loc="upper right", fontsize=8.5, frameon=True)
    date_axis(axes[-1], 5)
    axes[-1].set_xlabel("Departure Date (2022) — days_left 1 (11 Feb) to 49 (31 Mar)")
    fig.suptitle(f"49-Day Daily Mean Flight Fares (1 INR = {INR_TO_MYR} RM, ref {EXCHANGE_RATE_DATE})",
                 fontsize=13, fontweight="bold", y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(EDA_DIR / "01_daily_mean_fare_rm.png", dpi=300)
    plt.close(fig)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 6.8), sharex=True)
    ax1.bar(daily["date"], daily["n_economy"], label="Economy", color="#5da5da", width=0.75)
    ax1.bar(daily["date"], daily["n_business"], bottom=daily["n_economy"], label="Business", color="#d95f02", width=0.75)
    ax1.axvline(val_start, linestyle="--", color="#333333", linewidth=1.2)
    ax1.set_title("Daily Flight Volume by Cabin Class", loc="left", fontweight="bold")
    ax1.set_ylabel("Number of Flights")
    ax1.legend(loc="lower right", frameon=True)

    share_pct = daily["business_share"] * 100.0
    ax2.plot(daily["date"], share_pct, marker="o", markersize=4, linewidth=2, color="#8c2d04")
    ax2.axhline(share_pct.mean(), linestyle=":", color="#555555", label=f"Mean share: {share_pct.mean():.1f}%")
    ax2.axvline(val_start, linestyle="--", color="#333333", linewidth=1.2, label="Train/Val split (25 Mar)")
    ax2.set_title("Business-Class Share of Daily Listings (%)", loc="left", fontweight="bold")
    ax2.set_ylabel("Business Share (%)")
    ax2.set_ylim(0, max(45, share_pct.max() + 5))
    ax2.legend(loc="lower right", frameon=True)
    date_axis(ax2, 5)
    ax2.set_xlabel("Departure Date (2022)")
    fig.suptitle("Daily Volume and Cabin-Class Mix Check (49 Days)", fontsize=13, fontweight="bold", y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(EDA_DIR / "02_daily_volume_and_class_mix.png", dpi=300)
    plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(12, 7.8))
    components = [
        (axes[0, 0], decomp.trend, "Trend Component (7-day MA)", {"color": "#1f4e79", "linewidth": 2}),
        (axes[0, 1], decomp.seasonal, "Seasonal Component (period = 7)", {"color": "#2e8b57", "linewidth": 2}),
        (axes[1, 0], decomp.resid, "Residual Component",
         {"color": "#7f3c8d", "linewidth": 1.3, "marker": "o", "markersize": 3.5}),
    ]
    for ax, part, title, style in components:
        ax.plot(part.index, part.values, **style)
        if part is not decomp.trend:
            ax.axhline(0, color="#666666", linewidth=0.9)
        ax.set_title(title, loc="left", fontweight="bold")
        ax.set_ylabel("RM")
        date_axis(ax, 10)

    ax = axes[1, 1]
    x, w = np.arange(7), 0.38
    ax.bar(x - w / 2, dow_means.values, width=w, label="All 49 days", color="#4c72b0")
    ax.bar(x + w / 2, dow_means_stable.values, width=w, label="Stable tail (days 20–49)", color="#dd8452")
    ax.set_xticks(x, [day[:3] for day in WEEKDAYS])
    ax.set_title("Day-of-Week Mean Fare (RM)", loc="left", fontweight="bold")
    ax.set_ylabel("RM")
    ax.legend(fontsize=8.5, frameon=True)
    fig.suptitle(f"Weekly Seasonality & Additive Decomposition (ACF lag-1={acf_vals[1]:.2f}, lag-7={acf_vals[7]:.2f}; "
                 f"ADF raw p={adf_raw[1]:.3f})", fontsize=12, fontweight="bold", y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(EDA_DIR / "03_weekly_seasonality_and_decomposition.png", dpi=300)
    plt.close(fig)

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
