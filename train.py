"""Train baselines + ML models for every target/horizon, calibrate bands, evaluate on the held-out test period."""
import time, json, warnings
import numpy as np, pandas as pd, joblib
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from xgboost import XGBRegressor
import common as C

warnings.filterwarnings("ignore")
t0 = time.time()
grid = C.load_grid()
rows, models_dir = [], "models"
import os; os.makedirs(models_dir, exist_ok=True)


def make_models():
    return {
        "Linear Regression": make_pipeline(StandardScaler(), LinearRegression()),
        "Random Forest": RandomForestRegressor(n_estimators=80, max_depth=14, min_samples_leaf=20,
                                               max_features=0.5, n_jobs=-1, random_state=42),
        "Gradient Boosting": GradientBoostingRegressor(n_estimators=150, max_depth=4, learning_rate=0.08,
                                                       subsample=0.6, random_state=42),
        "XGBoost": XGBRegressor(n_estimators=300, max_depth=6, learning_rate=0.05, subsample=0.8,
                                colsample_bytree=0.8, n_jobs=-1, random_state=42),
    }


for tname, tcol in C.TARGETS.items():
    for hname, k in C.HORIZONS.items():
        X, y = C.build_features(grid, tcol, k)
        ok = X.notna().all(axis=1) & y.notna()
        X, y = X[ok], y[ok]
        tr = (X.index >= C.TRAIN_START) & (X.index <= C.TRAIN_END)
        va = (X.index >= C.VAL_START) & (X.index <= C.VAL_END)
        te = X.index >= C.TEST_START
        # origins must not overlap train windows with later periods: drop last k origins from each split edge
        tr_idx = X.index[tr][: -k]
        va_idx = X.index[va][: -k]
        te_idx = X.index[te]
        Xtr, ytr = X.loc[tr_idx], y.loc[tr_idx]
        Xva, yva = X.loc[va_idx], y.loc[va_idx]
        Xte, yte = X.loc[te_idx], y.loc[te_idx]
        train_sums = y[(X.index >= C.TRAIN_START) & (X.index <= C.TRAIN_END)]
        thr = dict(p90=float(train_sums.quantile(.90)), p95=float(train_sums.quantile(.95)))

        preds_val, preds_te = {}, {}
        # ---- baselines (no fitting)
        s = grid[tcol]
        last_k = s.rolling(k).sum()                       # naive: repeat the last k-interval window
        ma8 = s.rolling(8).mean() * k                     # moving average (8 intervals) scaled to window
        for nm, ser in [("Naive", last_k), ("Moving Average", ma8), ("Seasonal Naive (1 week)", X["prev_week_window"])]:
            preds_val[nm] = ser.reindex(Xva.index).fillna(0).values
            preds_te[nm] = ser.reindex(Xte.index).fillna(0).values
        # ---- fitted models
        for nm, mdl in make_models().items():
            ts = time.time()
            mdl.fit(Xtr, ytr)
            preds_val[nm] = np.maximum(mdl.predict(Xva), 0)
            preds_te[nm] = np.maximum(mdl.predict(Xte), 0)
            if nm == "XGBoost":
                mdl.save_model(f"{models_dir}/xgb_{tname}_{hname}.json")
            if nm == "Linear Regression":
                joblib.dump(mdl, f"{models_dir}/lr_{tname}_{hname}.joblib")
            print(f"{tname:11s} {hname:3s} {nm:18s} {time.time()-ts:6.1f}s", flush=True)
        for nm in preds_te:
            bands = C.calibrate_bands(preds_val[nm], yva.values)
            lo, hi = C.apply_bands(preds_te[nm], bands)
            m = C.metrics(yte.values, preds_te[nm])
            cover = float(np.mean((yte.values >= lo) & (yte.values <= hi)) * 100)
            rows.append(dict(target=tname, horizon=hname, model=nm, **m,
                             coverage90=cover, band_width=float(np.mean(hi - lo)),
                             thr_p90=thr["p90"], thr_p95=thr["p95"]))
            out = pd.DataFrame({"origin": Xte.index, "actual": yte.values, "pred": preds_te[nm],
                                "lower": lo, "upper": hi})
            out["target"], out["horizon"], out["model"] = tname, hname, nm
            rows[-1]["_preds"] = out

res = pd.DataFrame([{k: v for k, v in r.items() if k != "_preds"} for r in rows])
preds = pd.concat([r["_preds"] for r in rows], ignore_index=True)
for c in ("target", "horizon", "model"):
    preds[c] = preds[c].astype("category")
os.makedirs("outputs", exist_ok=True)
res.to_csv("outputs/metrics_ml.csv", index=False)
preds.to_parquet("outputs/test_predictions_ml.parquet", index=False)
print(res.round(2).to_string())
print("total", time.time() - t0)
