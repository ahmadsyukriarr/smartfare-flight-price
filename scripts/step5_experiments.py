"""Step 5: Chapter 7 improvement experiments, one change at a time from the current best.

Run everything:      python scripts/step5_experiments.py
Run selected ones:   python scripts/step5_experiments.py E1 E2
Rebuild the log:     python scripts/step5_experiments.py log
"""

from __future__ import annotations

import json
import sys

import numpy as np
import optuna
import pandas as pd
from joblib import Parallel, delayed
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestRegressor, StackingRegressor
from sklearn.feature_selection import RFE, mutual_info_regression
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import KFold, ParameterGrid
from sklearn.tree import DecisionTreeRegressor
from xgboost import XGBRegressor

from common import (FEATURES, MODEL_OUT, N_JOBS, RUN_DIR, SEED, TARGET, is_kept, load_run, load_split,
                    make_pipeline, make_preprocessor, run_cv, saved_folds, score)

SEARCH_FOLDS = 3  # searches use 3 of the 5 saved folds; every winner is then scored on all 5
RANK_ROWS = 20_000  # rows sampled from the training part to rank features
CURVE_SIZES = [10, 15, 20, 25, 30]
START = {"model": "tree", "params": {}, "log": False, "features": None}
ORDER = [f"E{i}" for i in range(1, 12)]


class TopFeatures(BaseEstimator, TransformerMixin):
    """Keep the k best encoded columns, ranked on the training part only."""

    def __init__(self, method: str = "mi", k: int = 20):
        self.method = method
        self.k = k

    def fit(self, X, y):
        X = np.asarray(X)
        rows = np.random.default_rng(SEED).choice(len(X), min(RANK_ROWS, len(X)), replace=False)
        Xs, ys = X[rows], np.asarray(y)[rows]
        if self.method == "mi":
            values = mutual_info_regression(Xs, ys, random_state=SEED, n_jobs=N_JOBS)
            self.order_ = np.argsort(-values, kind="stable")
        else:
            tree = DecisionTreeRegressor(min_samples_leaf=5, random_state=SEED)
            self.order_ = np.argsort(RFE(tree, n_features_to_select=1).fit(Xs, ys).ranking_, kind="stable")
        return self

    def transform(self, X):
        return np.asarray(X)[:, self.order_[: self.k]]


def make_model(name: str, params: dict):
    if name == "tree":
        return DecisionTreeRegressor(random_state=SEED, **params)
    if name == "forest":
        return RandomForestRegressor(random_state=SEED, n_jobs=N_JOBS, **params)
    if name == "xgb":
        return XGBRegressor(random_state=SEED, n_jobs=N_JOBS, **params)
    if name == "stack":
        members = [(n, make_model(n, p)) for n, p in params["members"]]
        # Rows are sorted by class, so scikit-learn's default unshuffled folds would each hold one class (MAPE 91.7%).
        return StackingRegressor(members, final_estimator=RidgeCV(), cv=KFold(3, shuffle=True, random_state=SEED))
    raise ValueError(name)


def feature_steps(features) -> list:
    if not features:
        return []
    method, k = features
    return [("features", PCA(k, random_state=SEED) if method == "pca" else TopFeatures(method, k))]


def build(spec: dict):
    return make_pipeline(make_model(spec["model"], spec["params"]), log_target=spec["log"],
                         steps=feature_steps(spec["features"]))


def current_best(upto: str | None = None) -> dict:
    """Replay the finished runs in order and return the last one that passed the keep rule."""
    best = {**load_run("M4"), "spec": START}
    for run_id in ORDER:
        if run_id == upto:
            break
        if (RUN_DIR / f"{run_id}.json").exists():
            run = load_run(run_id)
            if is_kept(run, best):
                best = run
    return best


def search_arrays(train: pd.DataFrame, spec: dict) -> list[tuple]:
    """Encode each search fold once so that trials only refit the model."""
    X, y = train[FEATURES], train[TARGET].to_numpy(float)
    t = np.log(y) if spec["log"] else y
    out = []
    for tr, va in saved_folds(train)[:SEARCH_FOLDS]:
        prep = make_preprocessor().fit(X.iloc[tr])
        out.append((prep.transform(X.iloc[tr]).astype(np.float32), t[tr],
                    prep.transform(X.iloc[va]).astype(np.float32), y[va]))
    return out


def fold_mape(name, params, log, A, ta, B, yb) -> float:
    pred = make_model(name, params).fit(A, ta).predict(B)
    return score(yb, np.exp(pred) if log else pred)["mape"]


def trial_mape(name, params, log, arrays, parallel: bool) -> float:
    if parallel:
        return float(np.mean(Parallel(n_jobs=SEARCH_FOLDS)(
            delayed(fold_mape)(name, params, log, *a) for a in arrays)))
    return float(np.mean([fold_mape(name, params, log, *a) for a in arrays]))


GRIDS = {
    "tree": {"max_depth": [15, 20, 25, None], "min_samples_leaf": [1, 2, 3, 5, 8, 12]},
    "xgb": {"max_depth": [10, 12, 14], "n_estimators": [300, 600], "min_child_weight": [1, 5],
            "learning_rate": [0.1]},
}


def suggest(trial, name: str) -> dict:
    if name == "tree":
        return {"max_depth": trial.suggest_int("max_depth", 10, 40),
                "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 20),
                "min_samples_split": trial.suggest_int("min_samples_split", 2, 40),
                "max_features": trial.suggest_float("max_features", 0.5, 1.0)}
    return {"max_depth": trial.suggest_int("max_depth", 8, 14),
            "n_estimators": trial.suggest_int("n_estimators", 300, 600, step=50),
            "learning_rate": trial.suggest_float("learning_rate", 0.05, 0.3, log=True),
            "min_child_weight": trial.suggest_int("min_child_weight", 1, 10),
            "subsample": trial.suggest_float("subsample", 0.7, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0)}


SPACE_TEXT = {
    "tree": "max_depth 10-40, min_samples_leaf 1-20, min_samples_split 2-40, max_features 0.5-1.0",
    "xgb": "max_depth 8-14, n_estimators 300-600, learning_rate 0.05-0.3 (log), min_child_weight 1-10, "
           "subsample 0.7-1.0, colsample_bytree 0.6-1.0",
}


def tune(train, best, name: str, method: str):
    """Grid and Optuna get the same number of trials for the same model."""
    arrays, log = search_arrays(train, best["spec"]), best["spec"]["log"]
    parallel = name == "tree"  # XGBoost already uses every core
    grid = list(ParameterGrid(GRIDS[name]))
    trials = []
    if method == "grid":
        for params in grid:
            trials.append({"params": params, "mape": trial_mape(name, params, log, arrays, parallel)})
        space = json.dumps(GRIDS[name])
    else:
        optuna.logging.set_verbosity(optuna.logging.WARNING)

        def objective(trial):
            params = suggest(trial, name)
            value = trial_mape(name, params, log, arrays, parallel)
            trials.append({"params": params, "mape": value})
            return value

        optuna.create_study(sampler=optuna.samplers.TPESampler(seed=SEED)).optimize(objective, n_trials=len(grid))
        space = SPACE_TEXT[name]
    winner = min(trials, key=lambda t: t["mape"])
    extra = {"search": {"method": method, "space": space, "trials": len(trials),
                        "best_params": winner["params"], "best_search_mape": winner["mape"], "history": trials}}
    return {**best["spec"], "model": name, "params": winner["params"]}, extra


def feature_curve(train, best, method: str):
    """Score several feature counts, then pick the smallest within 0.1 points of the best count."""
    spec, curve = best["spec"], {k: [] for k in CURVE_SIZES}
    for A, ta, B, yb in search_arrays(train, spec):
        step = (PCA(max(CURVE_SIZES), random_state=SEED) if method == "pca"
                else TopFeatures(method, max(CURVE_SIZES))).fit(A, ta)
        Ak, Bk = step.transform(A), step.transform(B)
        for k in CURVE_SIZES:
            curve[k].append(fold_mape(spec["model"], spec["params"], spec["log"], Ak[:, :k], ta, Bk[:, :k], yb))
    points = {k: float(np.mean(v)) for k, v in curve.items()}
    chosen = min(k for k, v in points.items() if v <= min(points.values()) + 0.10)
    return {**spec, "features": [method, chosen]}, {"curve": points, "chosen": chosen}


def experiment(run_id: str, train, best) -> tuple[str, str, dict, dict]:
    spec = best["spec"]
    if run_id == "E1":
        return "Target", "Predict log price, then convert back", {**spec, "log": True}, {}
    if run_id in ("E2", "E3", "E6", "E7"):
        name = "tree" if run_id in ("E2", "E3") else "xgb"
        method = "grid" if run_id in ("E2", "E6") else "optuna"
        new, extra = tune(train, best, name, method)
        label = {"tree": "Decision Tree", "xgb": "XGBoost"}[name]
        return "Tuning", f"{'Grid search' if method == 'grid' else 'Optuna'} on {label}", new, extra
    if run_id == "E4":
        tree = spec["params"] if spec["model"] == "tree" else {}
        return ("Combining", "Random Forest: 60 trees with the current tree settings",
                {**spec, "model": "forest", "params": {"n_estimators": 60, **tree}}, {})
    if run_id == "E5":
        return "Combining", "XGBoost with default settings", {**spec, "model": "xgb", "params": {}}, {}
    if run_id in ("E8", "E9", "E10"):
        method, label = {"E8": ("mi", "Mutual information: keep top {}"), "E9": ("rfe", "RFE: keep top {}"),
                         "E10": ("pca", "PCA: replace inputs with {} components")}[run_id]
        new, extra = feature_curve(train, best, method)
        return "Features", label.format(extra["chosen"]), new, extra
    if run_id == "E11":
        runs = {r: load_run(r) for r in ("E2", "E3", "E4", "E6", "E7")}
        tree = min("E2", "E3", key=lambda r: runs[r]["mape_mean"])
        xgb = min("E6", "E7", key=lambda r: runs[r]["mape_mean"])
        members = [[runs[r]["spec"]["model"], runs[r]["spec"]["params"]] for r in (tree, "E4", xgb)]
        return ("Combining", "Stacking of tree, forest and XGBoost with a ridge model on top",
                {**spec, "model": "stack", "params": {"members": members}}, {})
    raise ValueError(run_id)


def write_log() -> None:
    best, rows = {**load_run("M4"), "spec": START}, []
    path = [{"id": "M0", "step": "Mean price", "mape": load_run("M0")["mape_mean"]},
            {"id": "M4", "step": "Decision Tree", "mape": best["mape_mean"]}]
    for run_id in ORDER:
        if not (RUN_DIR / f"{run_id}.json").exists():
            continue
        r = load_run(run_id)
        kept = is_kept(r, best)
        rows.append({
            "id": run_id, "area": r["area"], "single_change": r["change"], "compared_with": best["id"],
            "cv_mape_mean": r["mape_mean"], "cv_mape_std": r["mape_std"], "cv_r2_mean": r["r2_mean"],
            "mae_rm": r["mae_rm_mean"], "change_in_mape": r["mape_mean"] - best["mape_mean"],
            "folds_better": sum(a < b for a, b in zip(r["fold_mape"], best["fold_mape"])),
            "train_time_s": r["fit_s"], "kept": "Yes" if kept else "No",
        })
        if kept:
            best = r
            path.append({"id": run_id, "step": r["change"], "mape": r["mape_mean"]})
    pd.DataFrame(rows).round(3).to_csv(MODEL_OUT / "experiment_log.csv", index=False)
    pd.DataFrame(path).round(3).to_csv(MODEL_OUT / "improvement_path.csv", index=False)
    print(pd.DataFrame(rows).round(3)[["id", "single_change", "compared_with", "cv_mape_mean",
                                      "folds_better", "train_time_s", "kept"]].to_string(index=False))


def main(names: list[str]) -> None:
    if names != ["log"]:
        train = load_split("train")
        for run_id in names or ORDER:
            best = current_best(upto=run_id)
            area, change, spec, extra = experiment(run_id, train, best)
            run_cv(run_id, area, change, lambda: build(spec), train, extra={"spec": spec, **extra})
    write_log()


if __name__ == "__main__":
    main(sys.argv[1:])
