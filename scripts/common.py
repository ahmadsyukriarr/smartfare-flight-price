"""Shared settings, preprocessing and scoring for the SmartFare prediction part."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
MODEL_OUT = ROOT / "outputs" / "models"
RUN_DIR = MODEL_OUT / "runs"
SAVED_MODEL = ROOT / "models" / "final_model.joblib"

SEED = 42
N_FOLDS = 5
TEST_SIZE = 0.20
N_JOBS = 6  # physical cores
INR_TO_MYR = 0.044909  # Bank Negara Malaysia, 1200 middle rate, 2026-12-23: 100 INR = RM 4.4909

NUMERIC = ["duration", "days_left"]
ORDERED = ["stops"]
CATEGORICAL = [
    "airline", "source_city", "departure_time", "arrival_time", "destination_city", "class",
]
FEATURES = NUMERIC + ORDERED + CATEGORICAL
TARGET = "price"

# Keep rule, fixed before any experiment was run.
MIN_GAIN_PP = 0.10  # CV MAPE must drop by at least this many percentage points
MIN_FOLDS_BETTER = 4  # and improve in at least this many of the 5 folds


def load_split(split: str) -> pd.DataFrame:
    """Return the 'train' or 'test' rows. Only step6 may ask for 'test'."""
    df = pd.read_csv(PROCESSED_DIR / "flights_prepared.csv.gz")
    return df[df["split"] == split].reset_index(drop=True)


def saved_folds(train: pd.DataFrame, column: str = "fold") -> list[tuple[np.ndarray, np.ndarray]]:
    fold = train[column].to_numpy()
    return [(np.flatnonzero(fold != k), np.flatnonzero(fold == k)) for k in range(N_FOLDS)]


def make_preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        [
            ("num", StandardScaler(), NUMERIC),
            ("stops", OrdinalEncoder(categories=[["zero", "one", "two_or_more"]]), ORDERED),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False, dtype=np.float32), CATEGORICAL),
        ],
        verbose_feature_names_out=False,
    )


def make_pipeline(model, *, log_target: bool = False, steps: list | None = None):
    """Encoding, scaling and any feature step are fitted inside each fold's training part."""
    pipe = Pipeline([("prep", make_preprocessor()), *(steps or []), ("model", model)])
    if log_target:
        return TransformedTargetRegressor(pipe, func=np.log, inverse_func=np.exp, check_inverse=False)
    return pipe


def score(y_true, y_pred) -> dict[str, float]:
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    err = y_true - y_pred
    return {
        "mape": float(np.mean(np.abs(err) / y_true) * 100),
        "r2": float(1 - np.sum(err**2) / np.sum((y_true - y_true.mean()) ** 2)),
        "mae_rm": float(np.mean(np.abs(err)) * INR_TO_MYR),
    }


def score_by_class(y_true, y_pred, cabin) -> dict[str, dict[str, float]]:
    y_true, y_pred, cabin = map(np.asarray, (y_true, y_pred, cabin))
    out = {"All": score(y_true, y_pred)}
    for c in ("Economy", "Business"):
        out[c] = score(y_true[cabin == c], y_pred[cabin == c])
    return out


def run_cv(exp_id: str, area: str, change: str, make_model, train: pd.DataFrame,
           fold_column: str = "fold", extra: dict | None = None) -> dict:
    """Score one configuration on the saved folds and write its result and out-of-fold predictions."""
    X, y = train[FEATURES], train[TARGET].to_numpy(float)
    oof, folds, fit_s, pred_s = np.zeros(len(y)), [], [], []
    for tr, va in saved_folds(train, fold_column):
        model = make_model()
        t0 = time.perf_counter()
        model.fit(X.iloc[tr], y[tr])
        t1 = time.perf_counter()
        oof[va] = model.predict(X.iloc[va])
        pred_s.append(time.perf_counter() - t1)
        fit_s.append(t1 - t0)
        folds.append(score(y[va], oof[va]))
    result = {
        "id": exp_id, "area": area, "change": change,
        "mape_mean": float(np.mean([f["mape"] for f in folds])),
        "mape_std": float(np.std([f["mape"] for f in folds], ddof=1)),
        "r2_mean": float(np.mean([f["r2"] for f in folds])),
        "r2_std": float(np.std([f["r2"] for f in folds], ddof=1)),
        "mae_rm_mean": float(np.mean([f["mae_rm"] for f in folds])),
        "fold_mape": [f["mape"] for f in folds],
        "by_class": score_by_class(y, oof, train["class"]),
        "fit_s": float(np.mean(fit_s)),
        "predict_us_per_row": float(np.sum(pred_s) / len(y) * 1e6),
        **(extra or {}),
    }
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    (RUN_DIR / f"{exp_id}.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    np.savez_compressed(RUN_DIR / f"{exp_id}_oof.npz", pred=oof.astype(np.float32))
    print(f"{exp_id:4s} MAPE {result['mape_mean']:6.2f} ± {result['mape_std']:.2f}  R2 {result['r2_mean']:.4f}  "
          f"MAE RM {result['mae_rm_mean']:.1f}  fit {result['fit_s']:.1f}s  | {change}", flush=True)
    return result


def load_run(exp_id: str) -> dict:
    return json.loads((RUN_DIR / f"{exp_id}.json").read_text(encoding="utf-8"))


def is_kept(new: dict, best: dict) -> bool:
    better = sum(n < b for n, b in zip(new["fold_mape"], best["fold_mape"]))
    return best["mape_mean"] - new["mape_mean"] >= MIN_GAIN_PP and better >= MIN_FOLDS_BETTER
