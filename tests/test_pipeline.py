"""Checks that the split, folds and pipeline cannot leak. Run: python -m pytest tests -q"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import common  # noqa: E402


@pytest.fixture(scope="module")
def data():
    return pd.read_csv(common.PROCESSED_DIR / "flights_prepared.csv.gz")


def test_split_is_complete_and_balanced(data):
    train, test = data[data["split"] == "train"], data[data["split"] == "test"]
    assert len(train) + len(test) == len(data) == 300_153
    assert (test["fold"] == -1).all() and set(train["fold"]) == set(range(common.N_FOLDS))
    shares = train.groupby("fold")["class"].apply(lambda s: (s == "Business").mean())
    assert shares.max() - shares.min() < 0.001


def test_grouped_folds_never_share_a_flight(data):
    train = data[data["split"] == "train"]
    assert train.groupby("flight")["fold_by_flight"].nunique().max() == 1


def test_no_forbidden_inputs():
    assert not {"price", "flight", "Unnamed: 0", "split", "fold"} & set(common.FEATURES)


def test_preprocessing_learns_only_from_its_training_part(data):
    part = data.sample(2000, random_state=0)
    tr, va = part.iloc[:1000], part.iloc[1000:]
    pipe = common.make_pipeline(LinearRegression()).fit(tr[common.FEATURES], tr["price"])
    scaler = pipe.named_steps["prep"].named_transformers_["num"]
    assert np.allclose(scaler.mean_, tr[common.NUMERIC].mean())
    assert not np.allclose(scaler.mean_, part[common.NUMERIC].mean())
    assert len(pipe.predict(va[common.FEATURES])) == len(va)


def test_score_uses_known_values():
    s = common.score([100, 200], [110, 180])
    assert s["mape"] == pytest.approx(10.0)
    assert s["r2"] == pytest.approx(0.9)


def test_stacking_shuffles_its_inner_folds():
    """Rows are sorted by class, so unshuffled inner folds would train on one class and predict the other."""
    from step5_experiments import make_model
    train = common.load_split("train")
    stack = make_model("stack", {"members": [["tree", {}]]})
    for _, inner in stack.cv.split(train):
        share = (train["class"].iloc[inner] == "Business").mean()
        assert 0.25 < share < 0.37
