# Short-Term Ferry Ticket Demand Forecasting (Toronto Island Ferry)

Forecasts tickets sold and redeemed in the next 15 min, 30 min, 1 h and 2 h from 15-minute ferry data (2015-05 to 2025-12), with 90% uncertainty bands, and serves them in a Streamlit dashboard.

## Headline results (held-out test: 2025-06-01 to 2025-12-21, sales)
| Model | MAE 15m | MAE 1h | MAE 2h | Accuracy 1h |
|---|---|---|---|---|
| Random Forest | 16.2 | 45.9 | 84.9 | 82.4% |
| XGBoost | 17.2 | 48.2 | 88.2 | 81.6% |
| SARIMA (hourly only) | n/a | 56.0 | 112.1 | 78.6% |
| Naive | 21.1 | 79.3 | 244.5 | 69.7% |
| Prophet | 35.6 | 134.5 | 262.7 | 48.5% |

Target = total tickets in the next window. Accuracy = 100 - WAPE. Full tables: `outputs/metrics_all.csv`, `outputs/kpi_*.csv`.

## Repository layout
- `common.py` data grid, features, metrics, interval calibration
- `train.py` baselines, linear regression, Random Forest, Gradient Boosting, XGBoost
- `ts_models.py`, `prophet_fix.py` SARIMA and Prophet (`prophet_fix.py` is the final Prophet; run it after `ts_models.py`)
- `evaluate.py` KPIs (accuracy, error drift, peak miss rate, band width, lead time), EDA stats, figures
- `app.py` Streamlit dashboard; `models/` XGBoost + linear models used live; `outputs/` results and figures
- `data.csv` raw Toronto Island Ferry Tickets file

## Run
```
pip install -r requirements.txt
python train.py && python ts_models.py && python prophet_fix.py && python evaluate.py   # ~25 min, 2 cores
python -c "import common as C; C.load_grid().iloc[-96*60:].to_parquet('outputs/recent_grid.parquet')"
streamlit run app.py
```
The app only needs `outputs/test_predictions_all.parquet`, `outputs/kpi_*.csv`, `outputs/recent_grid.parquet` and `models/` (all committed).

## Deploy (Streamlit Community Cloud)
Push this folder to GitHub, then create an app from the repo with `app.py` as the main file.

## Method notes and limitations
- Missing 15-min slots (29.9%) are treated as zero activity, flagged in `observed`.
- Split: train 2022-01 to 2025-03, calibrate bands 2025-04 to 05, test 2025-06 onward. Models are fitted once, not refitted during the test.
- Bands are empirical 90% intervals from calibration residuals; coverage on test is 85% to 91%.
- SARIMA runs on hourly data, so it has no 15/30-minute result.
- The largest peaks are under-predicted; no weather or event data.
