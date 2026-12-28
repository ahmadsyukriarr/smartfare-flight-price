"""Step 3: Time-series projection models, 7-day validation, 14-day forecast with ranges, and what-if scenarios."""

from __future__ import annotations

import json
import warnings
from itertools import product

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from statsmodels.tsa.exponential_smoothing.ets import ETSModel
from statsmodels.tsa.statespace.sarimax import SARIMAX

from common import PROCESSED_DIR, ROOT
from step2_time_series_eda import CHART_STYLE, date_axis, iso

warnings.filterwarnings("ignore")

OUT_DIR = ROOT / "outputs" / "projection"
FORECAST_HORIZON = 14
SEASONAL_PERIOD = 7
SEGMENTS = {"Overall": "mean_price_rm", "Economy": "economy_mean_rm", "Business": "business_mean_rm"}
NAIVE, HOLT, SARIMA = "Seasonal Naive (lag-7)", "Damped Holt ETS(A,Ad,N)", "SARIMA"


def compute_metrics(actual: np.ndarray, fc: dict[str, np.ndarray]) -> dict[str, float]:
    err = actual - fc["point"]
    in80 = (actual >= fc["lo80"]) & (actual <= fc["hi80"])
    in95 = (actual >= fc["lo95"]) & (actual <= fc["hi95"])
    return {
        "mae_rm": round(float(np.mean(np.abs(err))), 2),
        "rmse_rm": round(float(np.sqrt(np.mean(err**2))), 2),
        "mape_pct": round(float(np.mean(np.abs(err) / actual) * 100.0), 2),
        "pi80_coverage_pct": round(float(np.mean(in80) * 100.0), 1),
        "pi95_coverage_pct": round(float(np.mean(in95) * 100.0), 1),
    }


def forecast_seasonal_naive(series: pd.Series, steps: int) -> dict[str, np.ndarray]:
    """Repeat the last week. The range widens with each week ahead."""
    vals = series.to_numpy(dtype=float)
    point = np.resize(vals[-SEASONAL_PERIOD:], steps)
    weekly_change = vals[SEASONAL_PERIOD:] - vals[:-SEASONAL_PERIOD]
    sigma = np.std(weekly_change, ddof=1) * np.sqrt(np.arange(steps) // SEASONAL_PERIOD + 1)
    return {
        "point": point,
        "lo80": point - 1.2816 * sigma,
        "hi80": point + 1.2816 * sigma,
        "lo95": point - 1.9600 * sigma,
        "hi95": point + 1.9600 * sigma,
    }


def fit_and_forecast_ets(series: pd.Series, steps: int) -> tuple[dict[str, np.ndarray], dict[str, object]]:
    """Damped Holt, ETS(A,Ad,N): additive error, damped trend and no weekly pattern."""
    fit = ETSModel(series, error="add", trend="add", damped_trend=True, seasonal=None).fit(disp=False)
    pred = fit.get_prediction(start=len(series), end=len(series) + steps - 1)
    sf80, sf95 = pred.summary_frame(alpha=0.20), pred.summary_frame(alpha=0.05)
    forecast = {
        "point": sf95["mean"].to_numpy(float),
        "lo80": sf80["pi_lower"].to_numpy(float),
        "hi80": sf80["pi_upper"].to_numpy(float),
        "lo95": sf95["pi_lower"].to_numpy(float),
        "hi95": sf95["pi_upper"].to_numpy(float),
    }
    params = {
        "spec": "ETS(A,Ad,N)",
        "smoothing_level_alpha": round(float(fit.smoothing_level), 4),
        "smoothing_trend_beta": round(float(fit.smoothing_trend), 4),
        "damping_trend_phi": round(float(fit.damping_trend), 4),
        "aic": round(float(fit.aic), 2),
        "bic": round(float(fit.bic), 2),
    }
    return forecast, params


def select_sarima_order(train_series: pd.Series) -> tuple[tuple[int, int, int], tuple[int, int, int, int], float]:
    """Lowest-AIC SARIMA(p,1,q)(P,0,Q,7) on the training days. Differencing stays fixed so the AICs are comparable."""
    best_order, best_seasonal, best_aic = (1, 1, 0), (0, 0, 0, SEASONAL_PERIOD), np.inf
    for p, q, P, Q in product(range(3), range(3), range(2), range(2)):
        if not 1 <= p + q + P + Q <= 4:
            continue
        order, seasonal_order = (p, 1, q), (P, 0, Q, SEASONAL_PERIOD)
        try:
            res = SARIMAX(train_series, order=order, seasonal_order=seasonal_order).fit(disp=False, maxiter=100)
            if np.isfinite(res.aic) and res.mle_retvals.get("converged", True) and res.aic < best_aic:
                best_order, best_seasonal, best_aic = order, seasonal_order, float(res.aic)
        except Exception:  # an order that cannot be fitted is not a candidate
            continue
    return best_order, best_seasonal, round(best_aic, 2)


def fit_and_forecast_sarima(
    series: pd.Series, steps: int, order: tuple[int, int, int], seasonal_order: tuple[int, int, int, int]
) -> tuple[dict[str, np.ndarray], dict[str, object]]:
    res = SARIMAX(series, order=order, seasonal_order=seasonal_order).fit(disp=False, maxiter=150)
    fc = res.get_forecast(steps=steps)
    ci80, ci95 = fc.conf_int(alpha=0.20).to_numpy(float), fc.conf_int(alpha=0.05).to_numpy(float)
    forecast = {
        "point": fc.predicted_mean.to_numpy(float),
        "lo80": ci80[:, 0],
        "hi80": ci80[:, 1],
        "lo95": ci95[:, 0],
        "hi95": ci95[:, 1],
    }
    params = {
        "order": list(order),
        "seasonal_order": list(seasonal_order),
        "aic": round(float(res.aic), 2),
        "bic": round(float(res.bic), 2),
    }
    return forecast, params


def run_segment(daily: pd.DataFrame, col: str) -> dict:
    """Validate the methods on the last 7 days, then refit the two main ones on all 49 days for the projection."""
    full = daily.set_index("date")[col].asfreq("D")
    split = daily.set_index("date")["split"]
    train, val = full[split == "train"], full[split == "val"]

    order, seasonal_order, train_aic = select_sarima_order(train)
    ets_val, ets_train_params = fit_and_forecast_ets(train, len(val))
    sarima_val, sarima_train_params = fit_and_forecast_sarima(train, len(val), order, seasonal_order)
    ets_fut, ets_full_params = fit_and_forecast_ets(full, FORECAST_HORIZON)
    sarima_fut, sarima_full_params = fit_and_forecast_sarima(full, FORECAST_HORIZON, order, seasonal_order)

    val_forecasts = {NAIVE: forecast_seasonal_naive(train, len(val)), HOLT: ets_val, SARIMA: sarima_val}
    metrics = {name: compute_metrics(val.to_numpy(float), fc) for name, fc in val_forecasts.items()}
    return {
        "val_actual": val,
        "val_forecasts": val_forecasts,
        "metrics": metrics,
        "params": {
            "ets_train": ets_train_params,
            "ets_full": ets_full_params,
            "sarima_train": sarima_train_params,
            "sarima_full": sarima_full_params,
            "sarima_selected_train_aic": train_aic,
        },
        "primary_method": min((HOLT, SARIMA), key=lambda name: metrics[name]["rmse_rm"]),
        "future_forecasts": {HOLT: ets_fut, SARIMA: sarima_fut},
    }


def range_columns(fc: dict[str, np.ndarray], i: int) -> dict[str, float]:
    return {f"{bound}_rm": round(float(fc[bound][i]), 2) for bound in ("lo80", "hi80", "lo95", "hi95")}


def write_forecast_tables(results: dict, future_dates: pd.DatetimeIndex) -> None:
    errors, validation, forecast = [], [], []
    for segment, res in results.items():
        for model, metrics in res["metrics"].items():
            errors.append({"segment": segment, "model": model, "is_primary": model == res["primary_method"], **metrics})
        for model, fc in res["val_forecasts"].items():
            for i, (date, actual) in enumerate(res["val_actual"].items()):
                validation.append({
                    "segment": segment, "date": iso(date), "model": model,
                    "actual_rm": round(float(actual), 2),
                    "predicted_rm": round(float(fc["point"][i]), 2),
                    "error_rm": round(float(actual - fc["point"][i]), 2),
                    **range_columns(fc, i),
                })
        for model, fc in res["future_forecasts"].items():
            for i, date in enumerate(future_dates):
                forecast.append({
                    "segment": segment, "date": iso(date), "day_of_week": date.day_name(),
                    "days_left_projected": 50 + i, "horizon_day": i + 1,
                    "model": model, "is_primary": model == res["primary_method"],
                    "forecast_rm": round(float(fc["point"][i]), 2),
                    **range_columns(fc, i),
                })
    pd.DataFrame(errors).to_csv(OUT_DIR / "validation_errors.csv", index=False)
    pd.DataFrame(validation).to_csv(OUT_DIR / "validation_predictions_7d.csv", index=False)
    pd.DataFrame(forecast).to_csv(OUT_DIR / "forecast_14d.csv", index=False)


def write_scenario_tables(scenarios: list[tuple], future_dates: pd.DatetimeIndex) -> list[dict]:
    base = scenarios[0][2]
    base_mean = float(np.mean(base))
    by_day, summary = [], []
    for name, description, vals in scenarios:
        mean = float(np.mean(vals))
        summary.append({
            "scenario": name,
            "description": description,
            "mean_14d_rm": round(mean, 2),
            "min_14d_rm": round(float(np.min(vals)), 2),
            "max_14d_rm": round(float(np.max(vals)), 2),
            "delta_vs_baseline_rm": round(mean - base_mean, 2),
            "delta_vs_baseline_pct": round((mean / base_mean - 1.0) * 100.0, 2),
            "budget_100_tickets_rm": round(mean * 100.0, 2),
            "budget_delta_100_tickets_rm": round((mean - base_mean) * 100.0, 2),
        })
        for i, date in enumerate(future_dates):
            by_day.append({
                "date": iso(date), "day_of_week": date.day_name(), "horizon_day": i + 1, "scenario": name,
                "projected_rm": round(float(vals[i]), 2),
                "delta_vs_baseline_rm": round(float(vals[i] - base[i]), 2),
                "delta_vs_baseline_pct": round(float((vals[i] / base[i] - 1.0) * 100.0), 2),
            })
    pd.DataFrame(by_day).to_csv(OUT_DIR / "scenario_results_14d.csv", index=False)
    pd.DataFrame(summary).to_csv(OUT_DIR / "scenario_summary.csv", index=False)
    return summary


def segment_summary(res: dict) -> dict:
    fc = res["future_forecasts"][res["primary_method"]]
    return {
        "primary_method": res["primary_method"],
        "validation_metrics": res["metrics"],
        "model_params": res["params"],
        "forecast_14d_primary_mean_rm": round(float(np.mean(fc["point"])), 2),
        "forecast_14d_primary_range_95_rm": [round(float(np.min(fc["lo95"])), 2), round(float(np.max(fc["hi95"])), 2)],
        "forecast_14d_both_methods_mean_rm": {
            name: round(float(np.mean(f["point"])), 2) for name, f in res["future_forecasts"].items()},
    }


def validation_chart(daily: pd.DataFrame, res: dict) -> None:
    recent = daily[(daily["split"] == "train") & (daily["days_left"] >= 25)]
    actual, primary = res["val_actual"], res["primary_method"]
    dates = actual.index
    styles = {
        NAIVE: {"color": "#95a5a6", "linestyle": ":", "linewidth": 2, "marker": "^"},
        HOLT: {"color": "#1f77b4", "linestyle": "--", "linewidth": 2.2, "marker": "s"},
        SARIMA: {"color": "#d62728", "linestyle": "-.", "linewidth": 2.2, "marker": "D"},
    }
    fig, ax = plt.subplots(figsize=(11, 5.6))
    ax.plot(recent["date"], recent["mean_price_rm"], color="#7f8c8d", linewidth=1.8, marker="o", markersize=3.5,
            label="Recent Training History (days 25–42)")
    ax.plot(dates, actual, color="#111111", linewidth=2.4, marker="o", markersize=6, zorder=5,
            label="Actual Validation (days 43–49)")
    for name, style in styles.items():
        ax.plot(dates, res["val_forecasts"][name]["point"], markersize=5, **style,
                label=f"{name.split('(')[0].strip()} (RMSE RM {res['metrics'][name]['rmse_rm']:.2f})")
    ax.fill_between(dates, res["val_forecasts"][primary]["lo95"], res["val_forecasts"][primary]["hi95"],
                    color=styles[primary]["color"], alpha=0.14, label=f"{primary} 95% PI")
    ax.axvline(dates[0], color="#333333", linestyle="--", linewidth=1.2)
    ax.axvspan(dates[0], dates[-1], color="#eef4fa", alpha=0.5, zorder=0)
    ax.set_title("7-Day Holdout Validation: Overall Daily Mean Fare (RM) — 25 Mar to 31 Mar 2022",
                 loc="left", fontweight="bold", pad=10)
    ax.set(xlabel="Departure Date (2022)", ylabel="Mean Fare (RM)")
    date_axis(ax, 3)
    ax.legend(loc="lower left", fontsize=8.8, frameon=True)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "01_validation_comparison_7d.png", dpi=300)
    plt.close(fig)


def forecast_chart(daily: pd.DataFrame, res: dict, future_dates: pd.DatetimeIndex) -> None:
    primary = res["primary_method"]
    fc, holt, sarima = (res["future_forecasts"][name] for name in (primary, HOLT, SARIMA))
    fig, ax = plt.subplots(figsize=(11.5, 5.8))
    ax.plot(daily["date"], daily["mean_price_rm"], color="#1f4e79", linewidth=2.0, marker="o", markersize=3.2,
            label="Observed Daily Mean Fare (49 days)")
    for level, alpha in ((95, 0.14), (80, 0.25)):
        ax.fill_between(future_dates, fc[f"lo{level}"], fc[f"hi{level}"], color="#2e8b57", alpha=alpha,
                        label=f"{primary} {level}% Prediction Interval")
    ax.plot(future_dates, holt["point"], color="#2e8b57", linewidth=2.4, marker="s", markersize=4.5,
            label=f"Damped Holt ETS 14d Forecast (mean RM {np.mean(holt['point']):.2f})")
    ax.plot(future_dates, sarima["point"], color="#d62728", linestyle="--", linewidth=2.2, marker="D", markersize=4.2,
            label=f"SARIMA 14d Forecast (mean RM {np.mean(sarima['point']):.2f})")
    ax.axvline(daily["date"].max(), color="#333333", linestyle="--", linewidth=1.2)
    ax.axvspan(daily["date"].min(), daily.loc[daily["days_left"] == 15, "date"].iloc[0], color="#ff9900", alpha=0.08,
               label="Historical late-booking spike (days 1–15)")
    ax.axvspan(future_dates[0], future_dates[-1], color="#e8f5e9", alpha=0.35, zorder=0)
    ax.set_title("14-Day Overall Daily Mean Fare Projection with 80% & 95% Ranges (1 Apr – 14 Apr 2022)",
                 loc="left", fontweight="bold", pad=10)
    ax.set(xlabel="Departure Date (2022)", ylabel="Mean Fare (RM)")
    date_axis(ax, 7)
    ax.legend(loc="upper right", fontsize=8.5, frameon=True)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "02_forecast_14d_with_range.png", dpi=300)
    plt.close(fig)


def cabin_chart(daily: pd.DataFrame, results: dict, future_dates: pd.DatetimeIndex) -> None:
    fig, axes = plt.subplots(2, 1, figsize=(11.5, 7.6), sharex=True)
    for ax, segment, color in zip(axes, ("Economy", "Business"), ("#2e8b57", "#b22222")):
        res = results[segment]
        primary = res["primary_method"]
        other = SARIMA if primary == HOLT else HOLT
        fc, other_fc = res["future_forecasts"][primary], res["future_forecasts"][other]
        ax.plot(daily["date"], daily[SEGMENTS[segment]], color=color, linewidth=1.9, marker="o", markersize=3,
                label="Observed (49 days)")
        ax.fill_between(future_dates, fc["lo95"], fc["hi95"], color=color, alpha=0.14, label=f"{primary} 95% PI")
        ax.plot(future_dates, fc["point"], color=color, linewidth=2.4, marker="s", markersize=4.5,
                label=f"{primary} (Primary, mean RM {np.mean(fc['point']):.2f})")
        ax.plot(future_dates, other_fc["point"], color="#333333", linestyle="--", linewidth=1.8, marker="D",
                markersize=3.8, label=f"{other} (mean RM {np.mean(other_fc['point']):.2f})")
        ax.axvline(daily["date"].max(), color="#333333", linestyle="--", linewidth=1.1)
        ax.set_title(f"{segment} Class Daily Mean Fare (RM)", loc="left", fontweight="bold", pad=8)
        ax.set_ylabel("RM")
        ax.legend(loc="upper right", fontsize=8.5, frameon=True)
    date_axis(axes[-1], 7)
    axes[-1].set_xlabel("Departure Date (2022)")
    fig.suptitle("Cabin-Class 14-Day Fare Projections (1 Apr – 14 Apr 2022)", fontsize=13, fontweight="bold", y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(OUT_DIR / "03_cabin_class_projections_14d.png", dpi=300)
    plt.close(fig)


def scenario_chart(scenarios: list[tuple], summary: list[dict], fc: dict, future_dates: pd.DatetimeIndex) -> None:
    colors = ["#1f4e79", "#d95f02", "#b22222", "#7570b3", "#2e8b57"]
    labels = ["Baseline", "Fuel Surcharge\n(+10%)", "Late-Booking\nShift", "Corp. Mix\n(+10pp Bus.)",
              "Econ Promo\n(-10% Econ)"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.6), gridspec_kw={"width_ratios": [1.35, 1.0]})
    ax1.fill_between(future_dates, fc["lo95"], fc["hi95"], color=colors[0], alpha=0.10, label="Baseline 95% PI")
    for (name, _, vals), color, linestyle in zip(scenarios, colors, ("-", "--", "-.", ":", "--")):
        ax1.plot(future_dates, vals, color=color, linestyle=linestyle, marker="o", markersize=3.8, label=name,
                 linewidth=2.3 if name == "Baseline Forecast" else 2.0)
    ax1.set_title("Daily Projected Fare Under What-If Scenarios", loc="left", fontweight="bold")
    ax1.set(xlabel="Projected Departure Date (Apr 2022)", ylabel="Projected Mean Fare (RM)")
    date_axis(ax1, 3)
    ax1.legend(loc="best", fontsize=8.2, frameon=True)

    means = [row["mean_14d_rm"] for row in summary]
    bars = ax2.barh(np.arange(len(labels)), means, color=colors, height=0.58)
    ax2.set_yticks(np.arange(len(labels)), labels)
    ax2.invert_yaxis()
    ax2.set_xlabel("14-Day Mean Fare (RM)")
    ax2.set_title("14-Day Average Fare & Delta vs Baseline", loc="left", fontweight="bold")
    ax2.set_xlim(0, max(means) * 1.28)
    for bar, row in zip(bars, summary):
        mean, change = row["mean_14d_rm"], row["delta_vs_baseline_pct"]
        ax2.text(mean + 18, bar.get_y() + bar.get_height() / 2,
                 f"RM {mean:,.0f}" if change == 0 else f"RM {mean:,.0f} ({change:+.1f}%)",
                 va="center", fontsize=8.8, fontweight="bold" if change == 0 else "normal")
    fig.suptitle("What-If Scenario Analysis for 14-Day Fare Projection (1 Apr – 14 Apr 2022)",
                 fontsize=13, fontweight="bold", y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(OUT_DIR / "04_what_if_scenarios_14d.png", dpi=300)
    plt.close(fig)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    daily = pd.read_csv(PROCESSED_DIR / "daily_fares_49d.csv", parse_dates=["date"])
    future_dates = pd.date_range(daily["date"].max() + pd.Timedelta(days=1), periods=FORECAST_HORIZON)
    results = {segment: run_segment(daily, col) for segment, col in SEGMENTS.items()}
    write_forecast_tables(results, future_dates)

    primary = {segment: res["future_forecasts"][res["primary_method"]] for segment, res in results.items()}
    base, economy, business = (primary[segment]["point"] for segment in SEGMENTS)
    stable, late = daily[daily["days_left"] >= 20], daily[daily["days_left"] <= 15]
    stable_bus_share = float(stable["business_share"].mean())
    late_overall = float(late["mean_price_rm"].mean() / stable["mean_price_rm"].mean())
    late_economy = float(late["economy_mean_rm"].mean() / stable["economy_mean_rm"].mean())

    scenarios = [
        ("Baseline Forecast",
         f"Normal early-booking conditions ({results['Overall']['primary_method']}, "
         f"~{stable_bus_share * 100:.1f}% Business share)",
         base),
        ("Fuel Surcharge (+10%)",
         "Proposal primary what-if: uniform +10% jet-fuel surcharge shock across all cabins",
         base * 1.10),
        ("Late-Booking Shift (Days 1-15 Premium)",
         f"Compressed booking window applying empirical days 1-15 premium (+{(late_overall - 1) * 100:.1f}%)",
         base * late_overall),
        ("Corporate Mix Shift (+10 pp Business)",
         f"Business-class share rises from {stable_bus_share * 100:.1f}% to {(stable_bus_share + 0.10) * 100:.1f}%",
         base + 0.10 * (business - economy)),
        ("Early-Bird Economy Promo (-10% Econ)",
         "10% promotional discount on Economy fares; Business fares unchanged",
         base - 0.10 * (1.0 - stable_bus_share) * economy),
    ]
    scenario_summary = write_scenario_tables(scenarios, future_dates)

    val_dates = results["Overall"]["val_actual"].index
    summary = {
        "horizon_days": FORECAST_HORIZON,
        "forecast_range": [iso(future_dates[0]), iso(future_dates[-1])],
        "validation_range": [iso(val_dates[0]), iso(val_dates[-1])],
        "empirical_drivers": {
            "stable_days20_49_business_share": round(stable_bus_share, 4),
            "late_booking_overall_multiplier": round(late_overall, 4),
            "late_booking_economy_multiplier": round(late_economy, 4),
        },
        "segments": {segment: segment_summary(res) for segment, res in results.items()},
        "scenarios": scenario_summary,
    }
    (OUT_DIR / "projection_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    plt.rcParams.update(CHART_STYLE)
    validation_chart(daily, results["Overall"])
    forecast_chart(daily, results["Overall"], future_dates)
    cabin_chart(daily, results, future_dates)
    scenario_chart(scenarios, scenario_summary, primary["Overall"], future_dates)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
