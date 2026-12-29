# SmartFare: Flight Price Prediction

**Goal:** Predict the fare (in RM) of one flight ticket booked X days before departure, and project the average daily fare for the next 14 days, so a travel app can show travellers what a fair price looks like.

CCS4600 Data Mining Mini Project · Group 11 · Universiti Putra Malaysia · 2026

- **Notebook with outputs (Google Colab):** https://colab.research.google.com/drive/1Z7I51SMMbwC_Jpk655t63YhT3NQDQ2Kg
- **Dashboard (Streamlit):** https://smartfare-flight-price-group11.streamlit.app/

## Team

| Member | Role |
|---|---|
| Syukri | Project Lead & Data Engineer |
| Noor | Prediction Modeller |
| Irfan | Projection Analyst |
| Izzuddin | Dashboard & Story Lead |

## Business problem

Stakeholder: Product Manager at a Malaysian travel aggregator app.

- **Prediction:** What RM fare will a flight cost if booked X days before departure?
- **Projection:** How will the average daily fare move over the next 14 days, and when does the late-booking penalty start?

Indian route data is used as a proof of concept before moving to Malaysian routes.

## Results

| Question | Result |
|---|---|
| Final model (XGBoost) on the test set | MAPE 6.6%, R² 0.988 |
| Same model on flights it has never seen | MAPE 16.9%, R² 0.940 |
| Linear Regression on the test set | MAPE 42.7%, R² 0.909 |
| Average projected fare, 1 to 14 April 2022 | RM 837 |
| The same with a 10% fuel surcharge | RM 921 |

Our target was a MAPE of 10% or less and an R² of at least 0.95. The model meets it for flights like those in the data, but not for new flights.

**Limits:**

- Each departure date was priced only once, so the data can't tell a traveller to buy now or wait.
- Over three validation weeks, repeating last week's fares had a lower average error than both projection methods.

## Data

- **Source:** Kaggle, [Flight Price Prediction](https://www.kaggle.com/datasets/shubhambathwal/flight-price-prediction) (Bathwal, 2022), scraped from EaseMyTrip
- **Coverage:** 300,153 listings between 6 Indian cities, for departures from 11 Feb to 31 Mar 2022
- **Raw files (included in this repo):** `Clean_Dataset.csv` for the prediction and the daily fares, `economy.csv` and `business.csv` to check the dates, all in `data/raw/`
- **Currency:** 100 INR = RM 4.4909, the Bank Negara Malaysia middle rate (1200 session) on 23 December 2026. https://data.bnm.gov.my

The data has no personal information.

**Rules for the data:**

- Treat `data/raw/` as **read-only**. Never edit or overwrite these files.
- Cleaning is done in code (`scripts/step1_prepare_data.py`), which reads from `data/raw/` and saves the result to `data/processed/`.
- Everyone loads the cleaned data from `data/processed/`.

## How to run

You need Python 3.12.

```bash
git clone https://github.com/ahmadsyukriarr/smartfare-flight-price.git
cd smartfare-flight-price

python -m venv .venv
.venv\Scripts\activate          # Mac/Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run dashboard/app.py
```

The trained model and all results are included, so the dashboard opens without training anything.

For the notebook, open `notebooks/SmartFare_analysis.ipynb` in VS Code (select the `.venv` kernel) and run all cells.

## Reproduce the results

Run the scripts in this order from the project folder. Steps 1 to 4 take a few minutes. Step 5 takes about an hour because each experiment is timed on its own. If you have the code zip instead of this repo, unzip `CCS4600_MP_Group11_Data.zip` into the same folder first.

| Script | What it does | Writes to |
| --- | --- | --- |
| `scripts/step1_prepare_data.py` | Audits the data, locks the test set, saves the folds | `data/processed`, `outputs/data` |
| `scripts/step2_time_series_eda.py` | Builds and explores the 49-day fare series | `data/processed`, `outputs/eda` |
| `scripts/step3_projection_models.py` | Two projection methods, 14-day projection, scenarios | `outputs/projection` |
| `scripts/step3b_projection_checks.py` | Checks the projection on three weeks and tests a weekly pattern | `outputs/projection` |
| `scripts/step4_baseline_models.py` | Two baselines and three techniques | `outputs/models` |
| `scripts/step5_experiments.py` | Improvement experiments E1 to E11 and the experiment log | `outputs/models` |
| `scripts/step6_final_model.py candidates` | Training time, prediction time and model size | `outputs/models` |
| `scripts/step6_final_model.py grouped` | E12: the main candidates on flights they have never seen | `outputs/models` |
| `scripts/step6_final_model.py choose` | Applies the selection rule to pick the final model | `outputs/models` |
| `scripts/step6_final_model.py final` | Final model, test set, SHAP and charts | `models`, `outputs/models` |

Check the pipeline for leakage, and the dashboard for errors, with:

```bash
python -m pytest tests -q
```

To build the code and data zips for submission, fill in the links at the top of this file and run `python scripts/make_submission.py`.

## Folder structure

```
smartfare-flight-price/
├── data/
│   ├── raw/            # original Kaggle CSVs (read-only)
│   └── processed/      # cleaned data and the daily fare series
├── scripts/            # steps 1 to 6; common.py holds the shared settings
├── outputs/            # result tables and charts
├── models/             # final trained model
├── dashboard/          # Streamlit app
├── notebooks/          # walkthrough of the whole project (PC and Colab versions)
├── tests/              # leakage and dashboard checks
├── src/                # shared Python helpers for new work
├── requirements.txt
└── README.md
```

## Methods

- **Prediction:** Linear Regression, Decision Tree, KNN, Random Forest, XGBoost, Stacking; Grid Search and Optuna tuning; 5-fold CV; SHAP
- **Projection:** Damped Holt and SARIMA on the daily average fare; 14-day projection with 80% range; +10% fuel scenario

## Libraries

| Library | Used for |
|---|---|
| [pandas](https://pandas.pydata.org), [NumPy](https://numpy.org) | Loading, cleaning and summarising the data |
| [scikit-learn](https://scikit-learn.org) (Pedregosa et al., 2011) | Pipeline, models, cross-validation, Grid Search, feature selection |
| [XGBoost](https://xgboost.readthedocs.io) (Chen & Guestrin, 2016) | Final model |
| [Optuna](https://optuna.org) (Akiba et al., 2019) | Tuning |
| [SHAP](https://shap.readthedocs.io) (Lundberg & Lee, 2017) | Explaining the final model |
| [statsmodels](https://www.statsmodels.org) | Damped Holt and SARIMA |
| [Matplotlib](https://matplotlib.org) | Charts in the report |
| [Streamlit](https://streamlit.io), [Plotly](https://plotly.com/python/) | Dashboard |
| [joblib](https://joblib.readthedocs.io), [pytest](https://docs.pytest.org) | Saving the model, running the tests |

Exact versions are in `requirements.txt`. Full references for the cited papers are in the report.

## Team rules

- Never push directly to `main`; work on a branch and open a pull request. Branch protection is not enforced on this repo, so this is a team agreement.
- Every pull request needs one review from a teammate before merging.
- Branch names: `feature/<task>` or `fix/<issue>`.
- Pull `main` before starting work each day.
- One person per notebook; shared code goes in `src/`.
- Clear notebook outputs before committing.

## AI use

AI was used in this project with the lecturer's permission. The group submits a separate AI declaration with the report.
