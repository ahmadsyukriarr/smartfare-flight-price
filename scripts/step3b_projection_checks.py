"""Step 3b: evidence for the projection choices.

1. Does a weekly pattern help? Damped Holt against Holt-Winters with a 7-day season.
2. Does the ranking hold on other weeks? Three validation windows instead of one.
3. Why is the range wide? Refit without the 15 high-fare days closest to departure, and on fares divided by their mean.
4. Does the ranking depend on how the fit starts? Refit both methods on fares divided by their mean.
"""

from __future__ import annotations

import json
import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from statsmodels.tsa.exponential_smoothing.ets import ETSModel

from step3_projection_models import (FORECAST_HORIZON, OUT_DIR, PROCESSED_DIR, SEASONAL_PERIOD, fit_and_forecast_ets,
                                     fit_and_forecast_sarima, forecast_seasonal_naive, select_sarima_order)

warnings.filterwarnings("ignore")
WINDOW = 7
TRAIN_LENGTHS = [28, 35, 42]


def holt_winters(series: pd.Series, steps: int) -> np.ndarray:
    # Divided by the mean first: on RM values the optimiser stops early, and the error then changes with the exchange rate.
    level = series.mean()
    fit = ETSModel(series / level, error="add", trend="add", damped_trend=True, seasonal="add",
                   seasonal_periods=SEASONAL_PERIOD).fit(disp=False)
    return fit.forecast(steps).to_numpy(float) * level


def scaled_ets(series: pd.Series, steps: int) -> tuple[dict[str, np.ndarray], dict[str, object]]:
    """Damped Holt on fares divided by their mean, returned in RM."""
    level = series.mean()
    fc, params = fit_and_forecast_ets(series / level, steps)
    return {k: v * level for k, v in fc.items()}, params


def mape(actual, pred) -> float:
    return float(np.mean(np.abs(actual - pred) / actual) * 100)


def validate_window(segment: str, s: pd.Series, n: int) -> list[dict]:
    warnings.filterwarnings("ignore")
    train, actual = s.iloc[:n], s.iloc[n:n + WINDOW].to_numpy(float)
    order, seasonal, _ = select_sarima_order(train)
    preds = {
        "Repeat last week": forecast_seasonal_naive(train, WINDOW)["point"],
        "Damped Holt": fit_and_forecast_ets(train, WINDOW)[0]["point"],
        "Holt-Winters (weekly)": holt_winters(train, WINDOW),
        "SARIMA": fit_and_forecast_sarima(train, WINDOW, order, seasonal)[0]["point"],
    }
    return [{"segment": segment, "validated_on": f"days {n + 1}-{n + WINDOW}", "method": m,
             "mape_pct": round(mape(actual, p), 2)} for m, p in preds.items()]


def rescaled_fit(s: pd.Series, n: int) -> dict:
    """The same two methods on fares divided by their mean. A percentage error should not change, unless the fit is fragile."""
    warnings.filterwarnings("ignore")
    level = s.iloc[:n].mean()
    train, actual = s.iloc[:n] / level, s.iloc[n:n + WINDOW].to_numpy(float) / level
    order, seasonal, _ = select_sarima_order(train)
    return {"validated_on": f"days {n + 1}-{n + WINDOW}",
            "Damped Holt": round(mape(actual, fit_and_forecast_ets(train, WINDOW)[0]["point"]), 2),
            "SARIMA": round(mape(actual, fit_and_forecast_sarima(train, WINDOW, order, seasonal)[0]["point"]), 2)}


def main() -> None:
    daily = pd.read_csv(PROCESSED_DIR / "daily_fares_49d.csv", parse_dates=["date"]).set_index("date").asfreq("D")
    segments = {"Overall": "mean_price_rm", "Economy": "economy_mean_rm", "Business": "business_mean_rm"}
    jobs = [(name, daily[col], n) for name, col in segments.items() for n in TRAIN_LENGTHS]
    rows = [r for part in Parallel(n_jobs=3)(delayed(validate_window)(*j) for j in jobs) for r in part]
    table = pd.DataFrame(rows)
    table.to_csv(OUT_DIR / "rolling_validation.csv", index=False)
    pivot = table.pivot_table(index=["segment", "method"], columns="validated_on", values="mape_pct")
    pivot["mean"] = pivot.mean(axis=1).round(2)
    print(pivot.to_string())

    s = daily["mean_price_rm"]
    width = {}
    cases = (("all_49_days", 0, fit_and_forecast_ets), ("days_16_to_49", 15, fit_and_forecast_ets),
             ("all_49_days_divided_by_mean", 0, scaled_ets))
    for label, start, fit in cases:
        fc, _ = fit(s.iloc[start:], FORECAST_HORIZON)
        width[label] = {"mean_rm": round(float(fc["point"].mean()), 2),
                        "day14_80_low": round(float(fc["lo80"][-1]), 2), "day14_80_high": round(float(fc["hi80"][-1]), 2)}
    # Would each range have held in the past two weeks?
    for label, start, fit in cases:
        checks = []
        for n in (35, 42):
            fc, _ = fit(s.iloc[start:n], WINDOW)
            actual = s.iloc[n:n + WINDOW].to_numpy(float)
            checks.append({"validated_on": f"days {n + 1}-{n + WINDOW}", "mape_pct": round(mape(actual, fc["point"]), 2),
                           "days_inside_80": int(((actual >= fc["lo80"]) & (actual <= fc["hi80"])).sum()),
                           "days_inside_95": int(((actual >= fc["lo95"]) & (actual <= fc["hi95"])).sum())})
        width[label]["past_weeks"] = checks
    width["mape_when_fares_are_divided_by_their_mean"] = Parallel(n_jobs=3)(delayed(rescaled_fit)(s, n) for n in TRAIN_LENGTHS)
    print(json.dumps(width, indent=2))
    (OUT_DIR / "range_sensitivity.json").write_text(json.dumps(width, indent=2), encoding="utf-8")

    overall = pivot.loc["Overall"].drop(columns="mean")
    fig, ax = plt.subplots(figsize=(8, 4))
    x = np.arange(len(overall.columns))
    for i, (m, color) in enumerate(zip(overall.index, ["#257de0", "#f47230", "#00b894", "#f2a600"])):
        bars = ax.bar(x + (i - 1.5) * 0.2, overall.loc[m], width=0.19, color=color, label=m)
        ax.bar_label(bars, fmt="%.1f", fontsize=8)
    ax.set_xticks(x, overall.columns)
    ax.set(ylabel="MAPE (%)", title="Overall fare: error on three different validation weeks")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, ncol=2)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "05_rolling_validation.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    main()
