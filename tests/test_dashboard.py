"""Clicks through the three dashboard views. Run: python -m pytest tests -q"""

import json
import sys
from pathlib import Path

import joblib
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import common  # noqa: E402


def open_view(name: str) -> AppTest:
    app = AppTest.from_file(str(ROOT / "dashboard" / "app.py"), default_timeout=60).run()
    app.sidebar.radio[0].set_value(name).run()
    assert not app.exception
    return app


def metric(app: AppTest, label: str) -> str:
    return next(m.value for m in app.metric if m.label == label)


def test_overview_filters_change_the_numbers():
    app = open_view("Overview")
    assert metric(app, "Listings") == "206,666"
    app.selectbox[0].set_value("Business").run()
    assert metric(app, "Listings") == "93,487"
    app.multiselect[0].set_value(["Indigo"]).run()
    assert not app.exception and app.warning  # IndiGo sells no Business seats
    app.button[0].click().run()  # Clear filters
    assert metric(app, "Listings") == "206,666"


def test_overview_marks_the_same_late_booking_days_as_the_report():
    days = json.loads((ROOT / "outputs" / "eda" / "eda_summary.json").read_text(encoding="utf-8"))["late_booking_spike"]
    last = max(days["days_left_economy_ge_20pct_above_baseline"])
    assert any(f"up to {last} days before departure" in c.value for c in open_view("Overview").caption)


def test_prediction_matches_the_saved_model():
    app = open_view("Prediction")
    shown = float(metric(app, "Predicted fare").replace("RM", "").replace(",", ""))
    boxes = {b.label: b.value for b in app.selectbox}
    row = pd.DataFrame([{
        "duration": app.number_input[0].value, "days_left": app.slider[0].value, "stops": boxes["Stops"],
        "airline": boxes["Airline"], "source_city": boxes["From"], "departure_time": boxes["Departure time"],
        "arrival_time": boxes["Arrival time"], "destination_city": boxes["To"], "class": boxes["Class"]}])
    expected = joblib.load(common.SAVED_MODEL).predict(row[common.FEATURES])[0] * common.INR_TO_MYR
    assert shown == pytest.approx(expected, abs=0.51)


def test_prediction_blocks_impossible_choices():
    app = open_view("Prediction")
    boxes = {b.label: b for b in app.selectbox}
    assert boxes["From"].value not in boxes["To"].options
    boxes["Class"].set_value("Business").run()
    assert {b.label: b for b in app.selectbox}["Airline"].options == ["Air India", "Vistara"]


def test_scenario_selector_applies_the_fuel_rise():
    app = open_view("Projection")
    fare = lambda: float(metric(app, "Projected average, next 14 days").replace("RM", "").replace(",", ""))
    base = fare()
    app.selectbox[0].set_value("Fuel Surcharge (+10%)").run()
    assert fare() == pytest.approx(base * 1.10, abs=1.1)


def test_saved_results_exist():
    saved = json.loads((common.MODEL_OUT / "final_test_results.json").read_text(encoding="utf-8"))
    assert saved["test_rows"] == 60_031
