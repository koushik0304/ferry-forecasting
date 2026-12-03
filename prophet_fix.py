"""Prophet refit: sqrt-transformed target (stabilises variance / zero-heavy series), additive seasonality,
separate weekday/weekend daily shapes. Replaces the Prophet rows in the TS outputs."""
import time, warnings, logging
import numpy as np, pandas as pd
import common as C
from prophet import Prophet
warnings.filterwarnings("ignore"); logging.getLogger("prophet").setLevel(logging.ERROR); logging.getLogger("cmdstanpy").setLevel(logging.ERROR)
grid = C.load_grid(); rows, outs = [], []
for tname, tcol in C.TARGETS.items():
    ts = time.time(); s = grid[tcol]
    tr = s[C.TRAIN_START:C.TRAIN_END]
    train = pd.DataFrame({"ds": tr.index, "y": np.sqrt(tr.values)})
    train["is_weekend"] = train.ds.dt.dayofweek >= 5
    m = Prophet(daily_seasonality=False, weekly_seasonality=True, yearly_seasonality=10, seasonality_mode="additive",
                changepoint_prior_scale=0.01, interval_width=0.9)
    m.add_seasonality("daily_weekday", period=1, fourier_order=12, condition_name="is_weekday")
    m.add_seasonality("daily_weekend", period=1, fourier_order=12, condition_name="is_weekend")
    train["is_weekday"] = ~train["is_weekend"]
    m.add_country_holidays(country_name="CA")
    m.fit(train)
    fut = pd.DataFrame({"ds": s[C.VAL_START:].index}); fut["is_weekend"] = fut.ds.dt.dayofweek >= 5; fut["is_weekday"] = ~fut["is_weekend"]
    f = (m.predict(fut).set_index("ds")["yhat"].clip(lower=0) ** 2).reindex(grid.index)
    print(f"prophet {tname} {time.time()-ts:.0f}s", flush=True)
    for hname, k in C.HORIZONS.items():
        pw = f[::-1].rolling(k, min_periods=k).sum()[::-1].shift(-1)
        cs = s.cumsum(); act = cs.shift(-k) - cs
        trs = act[C.TRAIN_START:C.TRAIN_END].dropna(); thr = (float(trs.quantile(.9)), float(trs.quantile(.95)))
        va = pw[C.VAL_START:C.VAL_END].dropna().index[:-k]
        te = pw[C.TEST_START:].dropna().index; te = te[act.reindex(te).notna()]
        bands = C.calibrate_bands(pw.loc[va].values, act.loc[va].values)
        lo, hi = C.apply_bands(pw.loc[te].values, bands); y = act.loc[te].values; p = pw.loc[te].values
        rows.append(dict(target=tname, horizon=hname, model="Prophet", **C.metrics(y, p),
                         coverage90=float(np.mean((y >= lo) & (y <= hi)) * 100), band_width=float(np.mean(hi - lo)), thr_p90=thr[0], thr_p95=thr[1]))
        o = pd.DataFrame({"origin": te, "actual": y, "pred": p, "lower": lo, "upper": hi}); o["target"], o["horizon"], o["model"] = tname, hname, "Prophet"; outs.append(o)
mt = pd.read_csv("outputs/metrics_ts.csv"); mt = pd.concat([mt[mt.model != "Prophet"], pd.DataFrame(rows)], ignore_index=True); mt.to_csv("outputs/metrics_ts.csv", index=False)
pt = pd.read_parquet("outputs/test_predictions_ts.parquet"); 
for c in ("target", "horizon", "model"): pt[c] = pt[c].astype(str)
new = pd.concat([pt[pt.model != "Prophet"]] + outs, ignore_index=True)
for c in ("target", "horizon", "model"): new[c] = new[c].astype("category")
new.to_parquet("outputs/test_predictions_ts.parquet", index=False)
print(pd.DataFrame(rows)[["target", "horizon", "MAE", "RMSE", "WAPE", "coverage90"]].round(1).to_string())
