"""SmartFare dashboard. Run: streamlit run dashboard/app.py"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import xgboost as xgb

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "scripts"))
from common import CATEGORICAL, FEATURES, INR_TO_MYR, SAVED_MODEL  # noqa: E402

BLUE, TEAL, INK, MUTED, GRID = "#1D348A", "#478C88", "#11162B", "#4A5068", "#D3D7E1"
CLASS_COLOR = {"Economy": BLUE, "Business": TEAL}
TIMES = ["Early_Morning", "Morning", "Afternoon", "Evening", "Night", "Late_Night"]
STOPS = {"zero": "Direct", "one": "1 stop", "two_or_more": "2 or more stops"}
LABELS = {"duration": "Flight duration", "days_left": "Days before departure", "stops": "Stops", "airline": "Airline",
          "source_city": "From", "destination_city": "To", "departure_time": "Departure time",
          "arrival_time": "Arrival time", "class": "Class"}

st.set_page_config(page_title="SmartFare", page_icon=str(HERE / "static" / "icon.png"), layout="wide")


def pretty(value) -> str:
    return STOPS.get(value, str(value).replace("_", " "))


@st.cache_data(show_spinner="Loading 300,153 fares")
def load_flights() -> pd.DataFrame:
    df = pd.read_csv(ROOT / "data" / "processed" / "flights_prepared.csv.gz",
                     usecols=[*FEATURES, "price"])
    df["fare_rm"] = df["price"] * INR_TO_MYR
    return df


@st.cache_data
def load_projection():
    p, out = ROOT / "data" / "processed", ROOT / "outputs" / "projection"
    history = pd.read_csv(p / "daily_fares_49d.csv", parse_dates=["date"])
    forecast = pd.read_csv(out / "forecast_14d.csv", parse_dates=["date"])
    forecast = forecast[(forecast["segment"] == "Overall") & forecast["is_primary"]].reset_index(drop=True)
    scenarios = pd.read_csv(out / "scenario_results_14d.csv", parse_dates=["date"])
    summary = pd.read_csv(out / "scenario_summary.csv")
    return history, forecast, scenarios, summary


@st.cache_resource(show_spinner="Loading the fare model")
def load_model():
    results = json.loads((ROOT / "outputs" / "models" / "final_test_results.json").read_text(encoding="utf-8"))
    return joblib.load(SAVED_MODEL), results


def predict_rm(model, rows: pd.DataFrame) -> np.ndarray:
    return model.predict(rows[FEATURES]) * INR_TO_MYR


def fare_drivers(model, row: pd.DataFrame) -> pd.Series:
    """Exact SHAP values from XGBoost, added up per original input and shown as a % effect on fare."""
    pipe = model.regressor_
    z = np.asarray(pipe[:-1].transform(row[FEATURES]), dtype=np.float32)
    contrib = pipe.named_steps["model"].get_booster().predict(xgb.DMatrix(z), pred_contribs=True)[0][:-1]
    names = pipe.named_steps["prep"].get_feature_names_out()
    original = [next((c for c in CATEGORICAL if n.startswith(c + "_")), n) for n in names]
    return np.expm1(pd.Series(contrib).groupby(original).sum()) * 100


def chart(where, title: str, note: str, fig: go.Figure, height: int = 300, legend: bool = False, right: int = 16) -> None:
    """Draw one chart with its heading and units above it as page text, so they wrap on a phone."""
    fig.update_layout(height=height, margin=dict(l=0, r=right, t=30 if legend else 8, b=0), showlegend=legend, bargap=0.28,
                      font=dict(family="Figtree, sans-serif", size=13, color=MUTED), paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      hoverlabel=dict(bgcolor=INK, bordercolor=INK, font=dict(family="Figtree, sans-serif", size=13, color="#fff")),
                      legend=dict(orientation="h", y=1.02, yanchor="bottom", x=0, xanchor="left", title_text="", traceorder="normal"))
    fig.update_xaxes(showgrid=False, zeroline=False, ticks="", title_font_color=MUTED, automargin=True)
    fig.update_yaxes(gridcolor=GRID, zeroline=False, ticks="", tickformat=",", automargin=True)
    box = where.container(gap="small")
    box.subheader(title, anchor=False)
    box.caption(note)
    box.plotly_chart(fig, width="stretch", config={"displayModeBar": False}, alt=f"{title}. {note}")


def clear_filters() -> None:
    st.session_state.update(f_class="Economy", f_airline=[], f_from="All cities", f_to="All cities")


def overview() -> None:
    df = load_flights()
    st.title(":blue[How do fares] :green[compare?]", anchor=False)
    c1, c2, c3, c4 = st.columns(4)
    cabin = c1.selectbox("Class", ["Economy", "Business", "Both"], key="f_class")
    airlines = c2.multiselect("Airline", sorted(df["airline"].unique()), format_func=pretty, placeholder="All airlines", key="f_airline")
    source = c3.selectbox("From", ["All cities", *sorted(df["source_city"].unique())], key="f_from")
    dest = c4.selectbox("To", ["All cities", *sorted(df["destination_city"].unique())], key="f_to")

    keep = pd.Series(True, index=df.index)
    if cabin != "Both":
        keep &= df["class"] == cabin
    if airlines:
        keep &= df["airline"].isin(airlines)
    if source != "All cities":
        keep &= df["source_city"] == source
    if dest != "All cities":
        keep &= df["destination_city"] == dest
    view = df[keep]
    if view.empty:
        st.warning("No flights match these filters. Only Vistara and Air India sell Business, "
                   "and From and To must be different cities.", icon=":material/search_off:")
        st.button("Clear filters", on_click=clear_filters)
        return

    k1, k2, k3, k4 = st.container(key="stats").columns(4)
    k1.metric("Average fare", f"RM {view['fare_rm'].mean():,.0f}")
    k2.metric("Middle fare (median)", f"RM {view['fare_rm'].median():,.0f}")
    k3.metric("Cheapest fare", f"RM {view['fare_rm'].min():,.0f}")
    k4.metric("Listings", f"{len(view):,}")

    left, right = st.columns([3, 2], gap="large")
    by_day = view.groupby(["class", "days_left"])["fare_rm"].mean().reset_index()
    note = "Average in RM"
    fig = go.Figure()
    for c, g in by_day.groupby("class"):
        fig.add_scatter(x=g["days_left"], y=g["fare_rm"], mode="lines", name=c, line=dict(color=CLASS_COLOR[c], width=2.5),
                        hovertemplate="%{x} days before departure<br>RM %{y:,.0f}<extra>" + c + "</extra>")
        # Same rule as the report: at least 20% above the average for days 20 to 49.
        late = g.loc[g["fare_rm"] >= 1.2 * g.loc[g["days_left"] >= 20, "fare_rm"].mean(), "days_left"]
        late = late[late < 20]
        if cabin != "Both" and len(late):
            fig.add_vrect(x0=1, x1=late.max() + 0.5, fillcolor=TEAL, opacity=0.16, line_width=0, layer="below")
            fig.add_annotation(x=late.max() + 1, y=0, text="Late booking penalty", showarrow=False, xanchor="left", yanchor="bottom",
                               font=dict(color=INK, size=13))
            note = f"Average in RM. Shaded: fares at least 20% above usual, up to {late.max()} days before departure"
    fig.update_yaxes(rangemode="tozero")
    fig.update_xaxes(title="Days before departure", tickvals=[1, 10, 20, 30, 40, 49], range=[1, 49])
    chart(left, "Fares by days before departure", note, fig, legend=cabin == "Both")

    by_air = view.groupby(["airline", "class"])["fare_rm"].agg(["mean", "size"]).reset_index()
    order = by_air.groupby("airline")["mean"].max().sort_values().index
    fig = go.Figure()
    for c, g in by_air.groupby("class"):
        g = g.set_index("airline").reindex(order).dropna()
        fig.add_bar(y=[pretty(a) for a in g.index], x=g["mean"], name=c, orientation="h", marker=dict(color=CLASS_COLOR[c], cornerradius=4),
                    text=[f"{v:,.0f}" for v in g["mean"]], textposition="outside", textfont=dict(color=INK, size=14), cliponaxis=False,
                    customdata=g["size"], hovertemplate="%{y}: RM %{x:,.0f}<br>%{customdata:,} listings<extra>" + c + "</extra>")
    fig.update_xaxes(visible=False)
    fig.update_yaxes(showgrid=False, tickfont=dict(color=INK, size=14), ticksuffix="  ",
                     categoryorder="array", categoryarray=[pretty(a) for a in order])
    chart(right, "Fares by airline", "Average in RM", fig, legend=cabin == "Both", right=48)

    route = view.pivot_table(index="source_city", columns="destination_city", values="fare_rm", aggfunc="mean")
    fig = go.Figure(go.Heatmap(z=route, x=route.columns, y=route.index, colorscale=[[0, "#DFE4F3"], [1, BLUE]], showscale=False,
                               xgap=3, ygap=3, texttemplate="%{z:,.0f}", textfont_size=14, hovertemplate="%{y} to %{x}: RM %{z:,.0f}<extra></extra>"))
    fig.update_xaxes(side="top")
    fig.update_yaxes(showgrid=False, autorange="reversed", ticksuffix="  ")
    chart(st, "Fares by route", "Average in RM. Rows are where you leave from, columns are where you go", fig, 320)
    st.info("**How to use this:** pick a class and route to see which airlines are cheapest and how much dearer "
            "seats close to departure are.")
    with st.expander("Show the numbers as a table"):
        table = view.groupby(["class", "airline", "source_city", "destination_city"])["fare_rm"].agg(["size", "mean", "median"]).reset_index()
        table["airline"] = table["airline"].map(pretty)
        table.columns = ["Class", "Airline", "From", "To", "Listings", "Average (RM)", "Median (RM)"]
        st.dataframe(table.round(0), width="stretch", hide_index=True)


def range_strip(fare: float, lo: float, hi: float, usual: float) -> str:
    """The likely range, this ticket and the route average on one RM 0 to maximum scale."""
    top = max(hi, usual) * 1.12
    at = lambda v: f"{100 * v / top:.1f}%"
    label = lambda v: f"clamp(6rem, {at(v)}, calc(100% - 3.2rem))"  # keeps the words inside the strip
    return (f'<div class="strip" role="img" aria-label="Predicted RM {fare:,.0f}. Likely range RM {lo:,.0f} to RM {hi:,.0f}. '
            f'Route average RM {usual:,.0f}."><span class="over" style="left:{label((lo + hi) / 2)}">Likely range</span>'
            f'<i class="track"></i><i class="band" style="left:{at(lo)};width:{at(hi - lo)}"></i><i class="usual" style="left:{at(usual)}"></i>'
            f'<i class="dot" style="left:{at(fare)}"></i><span class="under" style="left:{label(usual)}">Route average</span><span class="under zero">RM 0</span></div>')


def prediction() -> None:
    df = load_flights()
    model, results = load_model()
    st.title(":blue[What should] :green[this ticket cost?]", anchor=False)
    form, answer = st.columns(2, gap="large")
    ticket = form.container(border=True, key="ticket")
    pair = lambda: ticket.columns(2, wrap=False)
    a, b = pair()
    cabin = a.selectbox("Class", ["Economy", "Business"], key="p_class")
    sold = sorted(df.loc[df["class"] == cabin, "airline"].unique())
    airline = b.selectbox("Airline", sold, index=sold.index("Vistara"), format_func=pretty, key="p_airline",
                          help="Only airlines that sell the chosen class are listed.")
    a, b = pair()
    source = a.selectbox("From", sorted(df["source_city"].unique()), index=2, key="p_from")
    dest = b.selectbox("To", [c for c in sorted(df["destination_city"].unique()) if c != source], key="p_to")
    a, b = pair()
    dep = a.selectbox("Departure time", TIMES, index=1, format_func=pretty)
    arr = b.selectbox("Arrival time", TIMES, index=3, format_func=pretty)
    a, b = pair()
    stops = a.selectbox("Stops", list(STOPS), index=1, format_func=pretty)
    days = ticket.slider("Days before departure", 1, 49, 21)

    route = df[(df["source_city"] == source) & (df["destination_city"] == dest) & (df["class"] == cabin)]
    same = route[(route["airline"] == airline) & (route["stops"] == stops)]
    pool = next((g for g in (same[(same["departure_time"] == dep) & (same["arrival_time"] == arr)], same,
                             route[route["stops"] == stops], route) if len(g)), df)
    duration = b.number_input("Duration (hours)", 0.5, 50.0, float(round(pool["duration"].median(), 1)), 0.5,
                              key=f"dur-{airline}-{source}-{dest}-{stops}-{dep}-{arr}-{cabin}",
                              help="Filled in with the usual duration for this route. Change it if you know it.")
    row = pd.DataFrame([{"duration": duration, "days_left": days, "stops": stops, "airline": airline,
                         "source_city": source, "departure_time": dep, "arrival_time": arr,
                         "destination_city": dest, "class": cabin}])

    fare = float(predict_rm(model, row)[0])
    lo, hi = (fare * m for m in results["range80_multiplier"][cabin])
    usual = route["fare_rm"].mean()
    answer.container(key="answer").metric("Predicted fare", f"RM {fare:,.0f}")
    answer.html(range_strip(fare, lo, hi, usual))
    k1, k2 = answer.container(key="range").columns([5, 6])
    k1.metric("Likely range (80%)", f"RM {lo:,.0f} – {hi:,.0f}",
              help="Built from errors on flights the model had never seen, so it is cautious for known flights. "
                   f"It held {results['range80_test_coverage_pct']:.0f}% of the fares in our test set.")
    k2.metric(f"Average {cabin} fare on this route", f"RM {usual:,.0f}", f"{(fare / usual - 1) * 100:+.0f}% for this ticket",
              delta_color="off")
    if same.empty:
        answer.warning(f"The data has no {pretty(airline)} {cabin} flight from {source} to {dest} with "
                       f"{pretty(stops).lower()}. Treat this prediction as a rough guess.", icon=":material/warning:")

    answer.info("**How to use this:** compare a quoted price with the likely range. A quote above the range is worth "
                "checking against other airlines or times. The departure dates chart compares flights that leave on different "
                "dates. It does **not** show how one ticket's price changes while you wait.")

    left, right = st.columns(2, gap="large")
    drivers = fare_drivers(model, row).sort_values(key=np.abs)
    fig = go.Figure(go.Bar(x=drivers, y=[f"{LABELS[k]}: {pretty(row[k].iloc[0])}" for k in drivers.index], orientation="h",
                           marker=dict(color=[BLUE if v > 0 else TEAL for v in drivers], cornerradius=4),
                           text=[f"{v:+.0f}%" if abs(v) >= 0.5 else "under 1%" for v in drivers], textposition="outside",
                           textfont=dict(color=INK, size=13), cliponaxis=False, hovertemplate="%{y}: %{x:+.1f}%<extra></extra>"))
    room = max(12.0, 0.18 * (drivers.max() - drivers.min()))
    fig.update_xaxes(range=[min(drivers.min(), 0) - room, max(drivers.max(), 0) + room], showticklabels=False)
    fig.update_yaxes(showgrid=False, tickfont_color=INK, ticksuffix="  ")
    fig.add_vline(x=0, line=dict(color=MUTED, width=1))
    chart(left, "What pushes this fare up or down", "Effect on the predicted fare, against the model's average", fig, 330)

    every_day = pd.concat([row] * 49, ignore_index=True).assign(days_left=range(1, 50))
    curve = predict_rm(model, every_day)
    fig = go.Figure(go.Scatter(x=every_day["days_left"], y=curve, mode="lines", line=dict(color=BLUE, width=2.5),
                               hovertemplate="%{x} days before departure<br>RM %{y:,.0f}<extra></extra>"))
    fig.add_scatter(x=[days], y=[fare], mode="markers+text", text=[f"RM {fare:,.0f}"], textposition="top center", textfont=dict(color=INK, size=14),
                    marker=dict(color=TEAL, size=13, line=dict(color="#fff", width=2)), hoverinfo="skip")
    fig.update_yaxes(rangemode="tozero")
    fig.update_xaxes(title="Days before departure", tickvals=[1, 10, 20, 30, 40, 49])
    chart(right, "Same ticket, different departure dates", "Predicted fare in RM. The dot is your ticket", fig, 330)


def projection() -> None:
    history, forecast, scenarios, summary = load_projection()
    st.title(":blue[Where is the average fare] :green[heading?]", anchor=False)
    pick, k1, k2, k3 = st.container(key="stats").columns([7, 8, 8, 7], gap="medium")
    name = pick.selectbox("Scenario", summary["scenario"].tolist(), help="Fuel Surcharge (+10%) is the proposal's what-if.")
    chosen = summary.set_index("scenario").loc[name]
    pick.caption(chosen["description"])
    path = scenarios[scenarios["scenario"] == name].reset_index(drop=True)
    ratio = path["projected_rm"] / forecast["forecast_rm"]
    changed = chosen["delta_vs_baseline_rm"] != 0
    k1.metric("Average, last 14 days of data", f"RM {history['mean_price_rm'].tail(14).mean():,.0f}")
    k2.metric("Projected average, next 14 days", f"RM {chosen['mean_14d_rm']:,.0f}",
              f"{chosen['delta_vs_baseline_pct']:+.1f}% vs baseline" if changed else None, delta_color="off")
    k3.metric("Cost of 100 tickets", f"RM {chosen['budget_100_tickets_rm']:,.0f}",
              f"RM {chosen['budget_delta_100_tickets_rm']:+,.0f} vs baseline" if changed else None, delta_color="off")

    hi, lo, last = forecast["hi80_rm"] * ratio, forecast["lo80_rm"] * ratio, path["date"].iloc[-1]
    fig = go.Figure()
    fig.add_scatter(x=path["date"], y=hi, mode="lines", line_width=0, showlegend=False, hoverinfo="skip")
    fig.add_scatter(x=path["date"], y=lo, mode="lines", line_width=0, fill="tonexty",
                    fillcolor="rgba(71,140,136,0.22)", name="80% range", legendrank=3, hoverinfo="skip")
    fig.add_scatter(x=history["date"], y=history["mean_price_rm"], mode="lines", name="Actual", legendrank=1, line=dict(color=BLUE, width=2.5),
                    hovertemplate="%{x|%d %b}: RM %{y:,.0f}<extra>Actual</extra>")
    if changed:
        fig.add_scatter(x=forecast["date"], y=forecast["forecast_rm"], mode="lines", name="Baseline", legendrank=4,
                        line=dict(color=MUTED, width=2, dash="dot"), hovertemplate="%{x|%d %b}: RM %{y:,.0f}<extra>Baseline</extra>")
    fig.add_scatter(x=path["date"], y=path["projected_rm"], mode="lines", name="Projection", legendrank=2, line=dict(color="#2C6763", width=3),
                    hovertemplate="%{x|%d %b}: RM %{y:,.0f}<extra>Projection</extra>")
    for value in (hi.iloc[-1], path["projected_rm"].iloc[-1], lo.iloc[-1]):
        fig.add_annotation(x=last, y=value, text=f"RM {value:,.0f}", showarrow=False, xanchor="left", xshift=8, font=dict(color=INK, size=13))
    fig.update_yaxes(rangemode="tozero")
    fig.update_xaxes(tickformat="%d %b", range=[history["date"].iloc[0], last])
    chart(st, "Average fare by departure date", "Average in RM. The labels show the last projected day", fig, 400, legend=True, right=72)
    st.info("**How to use this:** plan travel budgets with the range, not only the line. The prices were collected at one "
            "point in time, so the next 14 days are flights 50 to 63 days ahead. The scenarios are assumptions, "
            "not forecasts of what will happen.")
    with st.expander("Show the numbers as a table"):
        table = summary[["scenario", "mean_14d_rm", "delta_vs_baseline_rm", "delta_vs_baseline_pct"]].copy()
        table.columns = ["Scenario", "Average (RM)", "Change (RM)", "Change (%)"]
        st.dataframe(table, width="stretch", hide_index=True)


st.html(HERE / "style.css")
st.logo(str(HERE / "static" / "logo.svg"), size="large")
VIEWS = {"Overview": ("bar_chart", overview), "Prediction": ("sell", prediction), "Projection": ("trending_up", projection)}
view = st.sidebar.radio("View", list(VIEWS), format_func=lambda v: f":material/{VIEWS[v][0]}: {v}", label_visibility="collapsed", key="view")
st.sidebar.caption(f"Proof of concept. 300,153 listings between six Indian cities, departures 11 Feb to 31 Mar 2022, "
                   f"one booking site. 1 INR = RM {INR_TO_MYR}.")
VIEWS[view][1]()
