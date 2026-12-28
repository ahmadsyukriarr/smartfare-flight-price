"""Step 1: audit the cleaned file, lock the test set and save the folds every experiment reuses."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold, train_test_split

from common import (CATEGORICAL, FEATURES, N_FOLDS, PROCESSED_DIR, RAW_DIR, ROOT, SEED, TARGET, TEST_SIZE)


def main() -> None:
    raw = pd.read_csv(RAW_DIR / "Clean_Dataset.csv")
    # The unnamed first column is the row number. All Economy rows come first, so it gives away the class.
    df = raw.drop(columns=raw.columns[0])

    if df.isna().any().any() or (df[TARGET] <= 0).any():
        raise ValueError("Unexpected missing values or non-positive prices in Clean_Dataset.csv")

    same_features = df.duplicated(FEATURES + ["flight"], keep=False)
    prices_per_group = df[same_features].groupby(FEATURES + ["flight"], observed=True)[TARGET].nunique()
    between = df.groupby("class")[TARGET].transform("mean")

    idx_train, idx_test = train_test_split(
        np.arange(len(df)), test_size=TEST_SIZE, random_state=SEED, shuffle=True, stratify=df["class"])
    df["split"] = "train"
    df.loc[idx_test, "split"] = "test"
    df["fold"] = -1
    df["fold_by_flight"] = -1

    train = df.loc[idx_train]
    random_folds = StratifiedKFold(N_FOLDS, shuffle=True, random_state=SEED)
    flight_folds = StratifiedGroupKFold(N_FOLDS, shuffle=True, random_state=SEED)
    for k, (_, va) in enumerate(random_folds.split(train, train["class"])):
        df.loc[train.index[va], "fold"] = k
    for k, (_, va) in enumerate(flight_folds.split(train, train["class"], groups=train["flight"])):
        df.loc[train.index[va], "fold_by_flight"] = k

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(PROCESSED_DIR / "flights_prepared.csv.gz", index=False)

    seen = set(map(tuple, df.loc[idx_train, FEATURES].itertuples(index=False)))
    test_seen = np.mean([tuple(r) in seen for r in df.loc[idx_test, FEATURES].itertuples(index=False)])
    summary = {
        "rows": len(df),
        "input_columns": len(raw.columns) - 2,
        "missing_values": int(raw.isna().sum().sum()),
        "duplicate_rows_without_index": int(raw.drop(columns=raw.columns[0]).duplicated().sum()),
        "rows_sharing_all_inputs": int(same_features.sum()),
        "input_groups_with_different_prices": int((prices_per_group > 1).sum()),
        "class_changes_in_file_order": int((raw["class"] != raw["class"].shift()).sum() - 1),
        "r2_from_class_alone": round(float(((between - df[TARGET].mean()) ** 2).sum()
                                           / ((df[TARGET] - df[TARGET].mean()) ** 2).sum()), 4),
        "flight_codes": int(df["flight"].nunique()),
        "test_rows_whose_inputs_also_occur_in_train_pct": round(float(test_seen * 100), 1),
        "categories": {c: sorted(df[c].unique().tolist()) for c in CATEGORICAL + ["stops"]},
        "business_airlines": sorted(df.loc[df["class"] == "Business", "airline"].unique().tolist()),
        "price_inr": {c: {k: round(float(v), 1) for k, v in g[TARGET].describe().items()}
                      for c, g in df.groupby("class")},
        "duration_hours": [float(df["duration"].min()), float(df["duration"].max())],
        "days_left": [int(df["days_left"].min()), int(df["days_left"].max())],
        "train_rows": len(idx_train),
        "test_rows": len(idx_test),
        "business_share": {"train": round(float((train["class"] == "Business").mean()), 4),
                           "test": round(float((df.loc[idx_test, "class"] == "Business").mean()), 4)},
    }
    out = ROOT / "outputs" / "data"
    out.mkdir(parents=True, exist_ok=True)
    (out / "data_audit.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "categories"}, indent=2))


if __name__ == "__main__":
    main()
