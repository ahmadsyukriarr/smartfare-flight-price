# SmartFare: Flight Price Prediction

**Goal:** Predict the fare (in RM) for a flight profile booked X days before departure, and project average fares for the next 14 days, so a travel app can advise travellers to *buy now or wait*.

Group 11 · Data Mining Mini Project · 2026

## Team

| Member | Role |
|---|---|
| Syukri | Project Lead & Data Engineer |
| Noor | Prediction Modeller |
| Irfan | Projection Analyst |
| Izzuddin | Dashboard & Story Lead |

## Business problem

Stakeholder: Product Manager at a Malaysian travel aggregator app.

- **Prediction:** What RM fare will a flight profile cost if booked X days before departure?
- **Projection:** How will the average daily fare move over the next 14 days, and when does the late-booking penalty spike?

Indian route data is used as a proof of concept before moving to Malaysian routes.

## Data

- **Source:** Kaggle, [Flight Price Prediction](https://www.kaggle.com/datasets/shubhambathwal/flight-price-prediction) (Bathwal, 2022), scraped from EaseMyTrip
- **Coverage:** Flights between India's 6 metro cities, 11 Feb to 31 Mar 2022
- **Size:** 300,153 rows × 12 columns (cleaned file)

The data is **not stored in this repo**. To get it:

1. Download the dataset from the Kaggle link above (free account needed).
2. Unzip it and place the cleaned CSV in `data/raw/`.

## How to run

```bash
git clone https://github.com/ahmadsyukriarr/smartfare-flight-price.git
cd smartfare-flight-price

python -m venv .venv
.venv\Scripts\activate          # Mac/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

Then open a notebook in `notebooks/` in VS Code (select the `.venv` kernel) and run all cells.

## Folder structure

```
smartfare-flight-price/
├── data/
│   └── raw/            # Kaggle CSV goes here (not committed)
├── notebooks/          # one notebook per person or task
├── src/                # shared Python helpers
├── requirements.txt
└── README.md
```

## Methods (planned)

- **Prediction:** Linear Regression, Decision Tree, KNN, Random Forest, XGBoost, Stacking; Grid Search and Optuna tuning; 5-fold CV; SHAP
- **Projection:** Holt-Winters vs ARIMA on daily average fare; 14-day projection with 80% range; +10% fuel scenario
- **Success metric:** MAPE ≤ 10% and R² ≥ 0.95, and better than Linear Regression

## Team rules

- Never push directly to `main`; work on a branch and open a pull request.
- Branch names: `feature/<task>` or `fix/<issue>`.
- Pull `main` before starting work each day.
- One person per notebook; shared code goes in `src/`.
- Clear notebook outputs before committing.