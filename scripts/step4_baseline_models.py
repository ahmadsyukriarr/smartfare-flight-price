"""Step 4: baselines and three Chapter 6 techniques, scored on the same saved folds."""

from __future__ import annotations

import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression
from sklearn.neighbors import KNeighborsRegressor
from sklearn.tree import DecisionTreeRegressor

from common import MODEL_OUT, N_JOBS, SEED, load_split, make_pipeline, run_cv

MODELS = {
    "M0": ("Baseline", "Mean price", lambda: DummyRegressor()),
    # One split is enough to separate Economy from Business, so this predicts each class's mean.
    "M1": ("Baseline", "Mean price per class (one-split tree)", lambda: DecisionTreeRegressor(max_depth=1)),
    "M2": ("Technique", "Linear Regression", lambda: LinearRegression()),
    "M3": ("Technique", "K-Nearest Neighbours (k=5)", lambda: KNeighborsRegressor(5, n_jobs=N_JOBS)),
    "M4": ("Technique", "Decision Tree (default settings)", lambda: DecisionTreeRegressor(random_state=SEED)),
}


def main() -> None:
    train = load_split("train")
    rows = []
    for run_id, (area, name, model) in MODELS.items():
        r = run_cv(run_id, area, name, lambda model=model: make_pipeline(model()), train)
        rows.append({
            "id": run_id, "model": name,
            "mape_mean": r["mape_mean"], "mape_std": r["mape_std"],
            "r2_mean": r["r2_mean"], "r2_std": r["r2_std"], "mae_rm": r["mae_rm_mean"],
            "economy_mape": r["by_class"]["Economy"]["mape"], "economy_r2": r["by_class"]["Economy"]["r2"],
            "business_mape": r["by_class"]["Business"]["mape"], "business_r2": r["by_class"]["Business"]["r2"],
            "fit_s": r["fit_s"], "predict_us_per_row": r["predict_us_per_row"],
        })
    pd.DataFrame(rows).round(4).to_csv(MODEL_OUT / "baseline_comparison.csv", index=False)


if __name__ == "__main__":
    main()
