"""Statistical time-series models: SARIMA (hourly, rolling states) and Prophet (15-minute, seasonality-aware).
Outputs predictions in the same long format as train.py so everything is comparable."""
import time, warnings, logging
import numpy as np, pandas as pd
import common as C

warnings.filterwarnings("ignore")
logging.getLogger("prophet").setLevel(logging.ERROR); logging.getLogger("cmdstanpy").setLevel(logging.ERROR)
t0 = time.time()
grid = C.load_grid()
rows, all_preds = [], []


def finish(tname, hname, nm, origin_index, pred_val, y_val, pred_te, y_te, thr):
    bands = C.calibrate_bands(pred_val, y_val)
    lo, hi = C.apply_bands(pred_te, bands)
    m = C.metrics(y_te, pred_te)
    rows.append(dict(target=tname, horizon=hname, model=nm, **m,
                     coverage90=float(np.mean((y_te >= lo) & (y_te <= hi)) * 100),
                     band_width=float(np.mean(hi - lo)), thr_p90=thr[0], thr_p95=thr[1]))
    out = pd.DataFrame({"origin": origin_index, "actual": y_te, "pred": pred_te, "lower": lo, "upper": hi})
    out["target"], out["horizon"], out["model"] = tname, hname, nm
    all_preds.append(out)


def window_actual(s, k):
    cs = s.cumsum()
    return (cs.shift(-k) - cs)


# ------------------------------------------------------------------ Prophet
from prophet import Prophet
for tname, tcol in C.TARGETS.items():
    ts = time.time()
    s = grid[tcol]
    train = s[C.TRAIN_START:C.TRAIN_END].reset_index()
    train.columns = ["ds", "y"]
    m = Prophet(daily_seasonality=True, weekly_seasonality=True, yearly_seasonality=True,
                seasonality_mode="multiplicative", changepoint_prior_scale=0.05, interval_width=0.9)
    m.add_country_holidays(country_name="CA")
    m.fit(train)
    fut = pd.DataFrame({"ds": s[C.VAL_START:].index})
    f = m.predict(fut)[["ds", "yhat"]].set_index("ds")["yhat"].clip(lower=0)
    f = f.reindex(grid.index)                           # NaN outside prediction period
    print(f"prophet {tname} fit+predict {time.time()-ts:.0f}s", flush=True)
    for hname, k in C.HORIZONS.items():
        pw = f[::-1].rolling(k, min_periods=k).sum()[::-1].shift(-1)    # sum f(o+1..o+k) at origin o
        act = window_actual(s, k)
        tr_sums = act[C.TRAIN_START:C.TRAIN_END].dropna()
        thr = (float(tr_sums.quantile(.9)), float(tr_sums.quantile(.95)))
        va = pw[C.VAL_START:C.VAL_END].dropna().index[:-k]
        te = pw[C.TEST_START:].dropna().index
        te = te[act.reindex(te).notna()]
        finish(tname, hname, "Prophet", te, pw.loc[va].values, act.loc[va].values,
               pw.loc[te].values, act.loc[te].values, thr)

# ------------------------------------------------------------------ SARIMA (hourly)
from statsmodels.tsa.statespace.sarimax import SARIMAX
for tname, tcol in C.TARGETS.items():
    ts = time.time()
    hourly = grid[tcol].resample("1h", label="right", closed="right").sum()
    fit_series = hourly["2024-03-01":C.TRAIN_END]
    mod = SARIMAX(np.sqrt(fit_series), order=(2, 0, 1), seasonal_order=(1, 0, 1, 24),
                  enforce_stationarity=False, enforce_invertibility=False)
    res = mod.fit(disp=False, maxiter=60)
    full = hourly["2024-03-01":]
    r2 = res.apply(np.sqrt(full), refit=False)
    fr = r2.filter_results
    Z = fr.design[:, :, 0]; T = fr.transition[:, :, 0]
    a = fr.filtered_state                                  # a_{t|t}, shape (k_states, nobs)
    f1 = (Z @ T @ a).ravel() ** 2                          # E[y_{t+1}] on original scale (sqrt back-transform)
    f2 = (Z @ T @ T @ a).ravel() ** 2
    f1 = pd.Series(np.maximum(f1, 0), index=full.index); f2 = pd.Series(np.maximum(f2, 0), index=full.index)
    print(f"sarima {tname} {time.time()-ts:.0f}s", flush=True)
    for hname, k in {"1h": 1, "2h": 2}.items():
        pw = f1 if k == 1 else f1 + f2
        cs = hourly.cumsum(); act = (cs.shift(-k) - cs)
        tr_sums = act[C.TRAIN_START:C.TRAIN_END].dropna()
        thr = (float(tr_sums.quantile(.9)), float(tr_sums.quantile(.95)))
        va = pw[C.VAL_START:C.VAL_END].index[:-k]
        te = pw[C.TEST_START:].index
        te = te[act.reindex(te).notna()]
        finish(tname, hname, "SARIMA", te, pw.loc[va].values, act.loc[va].values,
               pw.loc[te].values, act.loc[te].values, thr)

pd.DataFrame(rows).to_csv("outputs/metrics_ts.csv", index=False)
preds = pd.concat(all_preds, ignore_index=True)
for c in ("target", "horizon", "model"):
    preds[c] = preds[c].astype("category")
preds.to_parquet("outputs/test_predictions_ts.parquet", index=False)
print(pd.DataFrame(rows).round(2).to_string()); print("total", time.time() - t0)
