"""Step 6: choose the final model, check it on unseen flights, open the test set once and explain it.

python scripts/step6_final_model.py candidates   efficiency table for the main candidates (no test data)
python scripts/step6_final_model.py grouped      E12: the candidates on folds grouped by flight number
python scripts/step6_final_model.py choose       apply the selection rule and finish the improvement path
python scripts/step6_final_model.py final        fit the chosen model, score the test set, SHAP, charts
"""

from __future__ import annotations

import json
import sys
import time

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression

from common import (CATEGORICAL, FEATURES, INR_TO_MYR, MODEL_OUT, N_JOBS, RUN_DIR, SAVED_MODEL, SEED, TARGET,
                    load_run, load_split, make_pipeline, run_cv, saved_folds, score, score_by_class)
from step5_experiments import START, build

FINAL_FILE = MODEL_OUT / "final_choice.json"
TARGETS = {"mape": 10.0, "r2": 0.95}
UNSEEN_CHECK = ["M2", "M4", "E2", "E4", "E6", "E7"]
# Selection rule, fixed before the unseen-flight scores were known. Stacking is left out because it contains the forest.
CAN_BE_FINAL = ["E2", "E4", "E6", "E7"]
MAX_SIZE_MB = 100  # GitHub's file limit, which the hosted dashboard depends on
MAX_TICKET_MS = 200  # one prediction must feel instant
RULE = (f"Saved model under {MAX_SIZE_MB} MB and one prediction under {MAX_TICKET_MS} ms. Then the lowest MAPE on unseen "
        "flights. Models within one fold standard deviation of the lowest count as tied, and the tie goes to the lowest "
        "MAPE on random folds.")
BLUE, ORANGE, AQUA, GREY = "#257de0", "#f47230", "#00b894", "#8a8f98"
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "font.size": 10,
                     "axes.grid": True, "grid.alpha": 0.25, "axes.axisbelow": True})


def final_spec() -> tuple[str, dict]:
    run_id = json.loads(FINAL_FILE.read_text(encoding="utf-8"))["run"]
    return run_id, load_run(run_id)["spec"]


def candidates() -> None:
    """Fit each candidate once on the full training part, one at a time, and measure time and size."""
    train = load_split("train")
    X, y = train[FEATURES], train[TARGET].to_numpy(float)
    one_row = X.iloc[[0]]
    rows, tmp = [], MODEL_OUT / "size_check.joblib"
    names = {"M2": "Linear Regression", "M3": "KNN", "M4": "Decision Tree (default)"}
    from step4_baseline_models import MODELS

    for run_id in ["M2", "M3", "M4", "E2", "E3", "E4", "E6", "E7", "E11"]:
        r = load_run(run_id)
        model = build(r["spec"]) if "spec" in r else make_pipeline(MODELS[run_id][2]())
        t0 = time.perf_counter()
        model.fit(X, y)
        fit_s = time.perf_counter() - t0
        t0 = time.perf_counter()
        model.predict(X.iloc[:20_000])
        batch_us = (time.perf_counter() - t0) / 20_000 * 1e6
        t0 = time.perf_counter()
        for _ in range(20):
            model.predict(one_row)
        single_ms = (time.perf_counter() - t0) / 20 * 1e3
        joblib.dump(model, tmp, compress=3)
        rows.append({"id": run_id, "model": names.get(run_id, r["change"]), "cv_mape": r["mape_mean"],
                     "cv_mape_std": r["mape_std"], "fit_s_full_train": fit_s, "predict_us_per_record": batch_us,
                     "single_ticket_ms": single_ms, "size_mb": tmp.stat().st_size / 1e6})
        print({k: round(v, 3) if isinstance(v, float) else v for k, v in rows[-1].items()}, flush=True)
    tmp.unlink()
    pd.DataFrame(rows).round(3).to_csv(MODEL_OUT / "efficiency.csv", index=False)


def grouped() -> None:
    """E12: score the candidates on folds that hold out whole flight numbers, so no model has seen them."""
    train, rows = load_split("train"), []
    for run_id in UNSEEN_CHECK:
        r = load_run(run_id)
        spec = r.get("spec", START)
        make = (lambda: make_pipeline(LinearRegression())) if run_id == "M2" else (lambda: build(spec))
        g = run_cv(f"E12-{run_id}", "Leakage check", f"{run_id} on folds grouped by flight number", make, train,
                   fold_column="fold_by_flight", extra=None if run_id == "M2" else {"spec": spec})
        rows.append({"id": run_id, "model": r["change"], "mape_random_folds": r["mape_mean"],
                     "mape_unseen_flights": g["mape_mean"], "std_unseen_flights": g["mape_std"],
                     "r2_random_folds": r["r2_mean"], "r2_unseen_flights": g["r2_mean"],
                     "economy_mape_unseen": g["by_class"]["Economy"]["mape"],
                     "business_mape_unseen": g["by_class"]["Business"]["mape"]})
    pd.DataFrame(rows).round(3).to_csv(MODEL_OUT / "unseen_flights.csv", index=False)


def choose() -> None:
    eff = pd.read_csv(MODEL_OUT / "efficiency.csv").set_index("id")
    table = eff.join(pd.read_csv(MODEL_OUT / "unseen_flights.csv").set_index("id").drop(columns="model")).loc[CAN_BE_FINAL]
    fits = table[(table["size_mb"] < MAX_SIZE_MB) & (table["single_ticket_ms"] < MAX_TICKET_MS)]
    lowest = fits.loc[fits["mape_unseen_flights"].idxmin()]
    tied = fits[fits["mape_unseen_flights"] <= lowest["mape_unseen_flights"] + lowest["std_unseen_flights"]]
    run_id = tied["cv_mape"].idxmin()
    FINAL_FILE.write_text(json.dumps({"run": run_id, "rule": RULE, "within_limits": list(fits.index),
                                      "tied_on_unseen_flights": list(tied.index)}, indent=2), encoding="utf-8")
    path = pd.read_csv(MODEL_OUT / "improvement_path.csv")
    path = path[path["id"] != "Final"]
    if path["id"].iloc[-1] != run_id:
        path.loc[len(path)] = ["Final", f"{run_id}, chosen by the selection rule", round(load_run(run_id)["mape_mean"], 3)]
    path.to_csv(MODEL_OUT / "improvement_path.csv", index=False)
    print(table.round(3).to_string(), FINAL_FILE.read_text(encoding="utf-8"), path.to_string(index=False), sep="\n")


def original_feature(column: str) -> str:
    return next((c for c in CATEGORICAL if column.startswith(c + "_")), column)


def final() -> None:
    run_id, spec = final_spec()
    train, test = load_split("train"), load_split("test")
    X, y = train[FEATURES], train[TARGET].to_numpy(float)
    y_test = test[TARGET].to_numpy(float)

    model = build(spec).fit(X, y)
    SAVED_MODEL.parent.mkdir(exist_ok=True)
    joblib.dump(model, SAVED_MODEL, compress=3)
    pred = model.predict(test[FEATURES])

    results = {"final_run": run_id, "change": load_run(run_id)["change"], "test_rows": len(test),
               "final": score_by_class(y_test, pred, test["class"])}
    for key, m in (("mean_price", DummyRegressor()), ("linear_regression", LinearRegression())):
        p = make_pipeline(m).fit(X, y).predict(test[FEATURES])
        results[key] = score_by_class(y_test, p, test["class"])
    final_all = results["final"]["All"]
    unseen = load_run(f"E12-{run_id}")
    results["unseen_flights_cv"] = {"mape": unseen["mape_mean"], "mape_std": unseen["mape_std"], "r2": unseen["r2_mean"],
                                    "by_class": unseen["by_class"]}
    results["targets_on_unseen_flights"] = {"mape_at_most_10": unseen["mape_mean"] <= TARGETS["mape"],
                                            "r2_at_least_0.95": unseen["r2_mean"] >= TARGETS["r2"]}
    results["targets"] = {
        "mape_at_most_10": final_all["mape"] <= TARGETS["mape"],
        "r2_at_least_0.95": final_all["r2"] >= TARGETS["r2"],
        "better_than_linear_regression": final_all["mape"] < results["linear_regression"]["All"]["mape"],
    }

    # Range the dashboard shows. It uses the errors on unseen flights, which are larger than on random folds.
    oof = np.load(RUN_DIR / f"E12-{run_id}_oof.npz")["pred"]
    ratio = pd.DataFrame({"class": train["class"], "ratio": y / oof})
    q = ratio.groupby("class")["ratio"].quantile([0.1, 0.9]).unstack()
    results["range80_multiplier"] = {c: [float(q.loc[c, 0.1]), float(q.loc[c, 0.9])] for c in q.index}
    lo, hi = (test["class"].map(q[k]).to_numpy() * pred for k in (0.1, 0.9))
    results["range80_test_coverage_pct"] = float(np.mean((y_test >= lo) & (y_test <= hi)) * 100)

    t = test.assign(pred=pred, ape=np.abs(y_test - pred) / y_test * 100,
                    route=test["source_city"] + " - " + test["destination_city"],
                    booking_window=pd.cut(test["days_left"], [0, 7, 15, 49], labels=["1-7", "8-15", "16-49"]).astype(str))
    groups = []
    for col in ("class", "airline", "booking_window", "stops", "route"):
        for (cabin, value), g in t.groupby(["class", col]) if col != "class" else (((c, c), g) for c, g in t.groupby(col)):
            groups.append({"group": col, "class": cabin, "value": value, "n": len(g), **score(g[TARGET], g["pred"])})
    pd.DataFrame(groups).round(3).to_csv(MODEL_OUT / "test_by_group.csv", index=False)
    worst = t.assign(actual_rm=y_test * INR_TO_MYR, predicted_rm=pred * INR_TO_MYR).nlargest(10, "ape")
    worst[FEATURES + ["actual_rm", "predicted_rm", "ape"]].round(2).to_csv(MODEL_OUT / "worst_predictions.csv", index=False)
    results["share_within_10pct"] = float((t["ape"] <= 10).mean() * 100)
    (MODEL_OUT / "final_test_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))

    explain(model, test)
    experiment_charts()
    scatter_chart(t)


def explain(model, test: pd.DataFrame) -> None:
    """SHAP on 1,000 test rows. Values are in log price, so they read as a percentage effect on fare."""
    pipe = getattr(model, "regressor_", model)
    sample = test.sample(1000, random_state=SEED)
    prep = pipe.named_steps["prep"]
    Z = np.asarray(pipe[:-1].transform(sample[FEATURES]), dtype=np.float32)
    explainer = shap.TreeExplainer(pipe.named_steps["model"])
    values = explainer.shap_values(Z, check_additivity=False)
    columns = [original_feature(c) for c in prep.get_feature_names_out()]
    by_feature = pd.DataFrame(values, columns=columns).T.groupby(level=0).sum().T
    importance = by_feature.abs().mean().sort_values()
    importance.rename("mean_abs_shap_log_price").sort_values(ascending=False).round(4).to_csv(MODEL_OUT / "shap_importance.csv")

    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    ax.barh(importance.index, importance.values, color=BLUE)
    for i, v in enumerate(importance.values):
        ax.text(v, i, f" {v:.2f}", va="center", fontsize=9)
    ax.set(xlabel="Mean absolute SHAP value (log price)", title="What moves the predicted fare")
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    fig.savefig(MODEL_OUT / "shap_importance.png", dpi=200)
    plt.close(fig)

    economy = np.flatnonzero((sample["class"] == "Economy").to_numpy() & (sample["days_left"] <= 7).to_numpy())[0]
    row = by_feature.iloc[economy].sort_values(key=np.abs)
    base = float(np.ravel(explainer.expected_value)[0])
    ticket = sample.iloc[economy]
    detail = {"ticket": {c: (v.item() if hasattr(v, "item") else v) for c, v in ticket[FEATURES].items()},
              "actual_rm": round(float(ticket[TARGET]) * INR_TO_MYR, 2),
              "predicted_rm": round(float(np.exp(base + row.sum())) * INR_TO_MYR, 2),
              "base_rm": round(float(np.exp(base)) * INR_TO_MYR, 2),
              "effect_pct": {k: round(float(np.expm1(v)) * 100, 1) for k, v in row[::-1].items()}}
    (MODEL_OUT / "shap_single_ticket.json").write_text(json.dumps(detail, indent=2), encoding="utf-8")
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    pct = np.expm1(row) * 100
    ax.barh([f"{k} = {ticket[k]}" for k in row.index], pct, color=[ORANGE if v > 0 else BLUE for v in pct])
    ax.axvline(0, color="#333333", lw=0.8)
    ax.set(xlabel="Effect on predicted fare (%)",
           title=f"One ticket: predicted RM {detail['predicted_rm']:.0f}, actual RM {detail['actual_rm']:.0f}")
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    fig.savefig(MODEL_OUT / "shap_single_ticket.png", dpi=200)
    plt.close(fig)


def experiment_charts() -> None:
    short = {"M0": "Mean price", "M4": "Decision Tree", "E1": "Log price", "E2": "Grid-tuned tree", "E3": "Optuna-tuned tree",
             "E4": "Random Forest", "E6": "XGBoost, grid", "E7": "XGBoost, Optuna", "E11": "Stacking"}
    path = pd.read_csv(MODEL_OUT / "improvement_path.csv")
    labels = [f"Final: {short[r.step.split(',')[0]]}" if r.id == "Final" else f"{r.id}  {short[r.id]}" for r in path.itertuples()]
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    y, limit = np.arange(len(path))[::-1], 10
    ax.barh(y, path["mape"].clip(upper=limit), color=[GREY] + [ORANGE if i == "Final" else BLUE for i in path["id"][1:]])
    ax.set_yticks(y, labels)
    for yi, v in zip(y, path["mape"]):
        ax.text(min(v, limit) - 0.12 if v > limit else v + 0.1, yi, f"{v:.2f}% (bar cut)" if v > limit else f"{v:.2f}%",
                va="center", ha="right" if v > limit else "left", fontsize=9, color="white" if v > limit else "black")
    ax.set_xlim(0, limit)
    ax.set(xlabel="Cross-validated MAPE (%)", title="Improvement path")
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    fig.savefig(MODEL_OUT / "improvement_path.png", dpi=200)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    for method, color, label in (("E8", BLUE, "Mutual information"), ("E9", ORANGE, "RFE"), ("E10", AQUA, "PCA")):
        curve = load_run(method)["curve"]
        ax.plot([int(k) for k in curve], list(curve.values()), marker="o", color=color, label=label)
    all_columns = pd.read_csv(MODEL_OUT / "experiment_log.csv").set_index("id").loc["E8", "compared_with"]
    ax.axhline(load_run(all_columns)["mape_mean"], color=GREY, lw=1.2, ls="--", label="All 35 columns")
    ax.set(xlabel="Number of features or components kept", ylabel="CV MAPE (%)", title="Number of features against score")
    ax.set_xticks([int(k) for k in curve])
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(MODEL_OUT / "feature_curve.png", dpi=200)
    plt.close(fig)


def scatter_chart(t: pd.DataFrame) -> None:
    s = t.sample(5000, random_state=SEED)
    fig, ax = plt.subplots(figsize=(5.6, 5))
    for cabin, color in (("Economy", BLUE), ("Business", ORANGE)):
        c = s[s["class"] == cabin]
        ax.scatter(c[TARGET] * INR_TO_MYR, c["pred"] * INR_TO_MYR, s=5, alpha=0.35, color=color, label=cabin)
    top = s[TARGET].max() * INR_TO_MYR
    ax.plot([0, top], [0, top], color="#333333", lw=0.9)
    ax.set(xlabel="Actual fare (RM)", ylabel="Predicted fare (RM)", title="Test set: predicted against actual fare")
    ax.legend(frameon=False, markerscale=3)
    fig.tight_layout()
    fig.savefig(MODEL_OUT / "predicted_vs_actual.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    {"candidates": candidates, "grouped": grouped, "choose": choose, "final": final}[sys.argv[1]]()
