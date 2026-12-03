"""Merge results, compute KPIs (accuracy, error drift, peak miss rate, band width, lead time), EDA stats and figures."""
import json, os
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import common as C

os.makedirs("outputs/figures", exist_ok=True)
plt.rcParams.update({"figure.dpi": 130, "axes.spines.top": False, "axes.spines.right": False,
                     "font.size": 9, "axes.grid": True, "grid.alpha": .25})
ORDER = ["Naive", "Moving Average", "Seasonal Naive (1 week)", "Linear Regression", "Random Forest",
         "Gradient Boosting", "XGBoost", "SARIMA", "Prophet"]
PAL = dict(zip(ORDER, ["#9aa0a6", "#c4c7cc", "#7f8c8d", "#e69f00", "#009e73", "#56b4e9", "#0072b2", "#cc79a7", "#d55e00"]))
HNUM = {"15m": 15, "30m": 30, "1h": 60, "2h": 120}

# ---------------------------------------------------------------- merge
met = pd.concat([pd.read_csv("outputs/metrics_ml.csv"), pd.read_csv("outputs/metrics_ts.csv")], ignore_index=True)
preds = pd.concat([pd.read_parquet("outputs/test_predictions_ml.parquet"),
                   pd.read_parquet("outputs/test_predictions_ts.parquet")], ignore_index=True)
for c in ("target", "horizon", "model"):
    preds[c] = preds[c].astype(str)
preds.to_parquet("outputs/test_predictions_all.parquet", index=False)
grid = C.load_grid()

# ---------------------------------------------------------------- hourly-origin fair comparison (includes SARIMA)
h = preds[preds.origin.dt.minute == 0]
fair = []
for (t, hz, m), g in h[h.horizon.isin(["1h", "2h"])].groupby(["target", "horizon", "model"]):
    fair.append(dict(target=t, horizon=hz, model=m, n=len(g), **C.metrics(g.actual, g.pred)))
fair = pd.DataFrame(fair)
fair.to_csv("outputs/metrics_hourly_origins.csv", index=False)

# ---------------------------------------------------------------- peak miss rate and lead time
peak_rows = []
for (t, hz, m), g in preds.groupby(["target", "horizon", "model"]):
    r = met[(met.target == t) & (met.horizon == hz) & (met.model == m)].iloc[0]
    peak = g.actual >= r.thr_p95
    alert = g.pred >= r.thr_p90
    peak_rows.append(dict(target=t, horizon=hz, model=m, n_peaks=int(peak.sum()),
                          peak_miss_rate=float(100 * (peak & ~alert).sum() / max(peak.sum(), 1)),
                          false_alarm_rate=float(100 * (~peak & alert).sum() / max((alert).sum(), 1))))
peaks = pd.DataFrame(peak_rows)

lead_rows = []
for t, tcol in C.TARGETS.items():
    s15 = grid[tcol]
    p95_15 = s15[C.TRAIN_START:C.TRAIN_END].quantile(.95)
    test_s = s15[C.TEST_START:]
    ev = test_s[(test_s >= p95_15) & (test_s.shift(1) < p95_15)].index          # spike onsets
    for m in [x for x in ORDER if x != "SARIMA"]:
        det = {}
        for hz, k in sorted(C.HORIZONS.items(), key=lambda kv: -kv[1]):
            g = preds[(preds.target == t) & (preds.horizon == hz) & (preds.model == m)].set_index("origin")
            thr = met[(met.target == t) & (met.horizon == hz) & (met.model == m)].thr_p90.iloc[0]
            origins = ev - pd.Timedelta(minutes=15 * k)
            ok = origins.isin(g.index)
            det[hz] = pd.Series(False, index=ev)
            det[hz][ok] = (g.loc[origins[ok], "pred"].values >= thr)
        D = pd.DataFrame(det)
        lead = np.zeros(len(D))
        for hz, k in sorted(C.HORIZONS.items(), key=lambda kv: kv[1]):         # ascending; keep the largest detecting horizon
            lead = np.where(D[hz].values, HNUM[hz], lead)
        lead_rows.append(dict(target=t, model=m, n_events=len(D), detected_pct=float((lead > 0).mean() * 100),
                              mean_lead_min=float(lead.mean()), mean_lead_when_detected=float(lead[lead > 0].mean()) if (lead > 0).any() else 0.0))
lead = pd.DataFrame(lead_rows)

# ---------------------------------------------------------------- KPI table
kpi = met.merge(peaks, on=["target", "horizon", "model"])
drift = []
for (t, m), g in met.groupby(["target", "model"]):
    gg = g.set_index("horizon")
    if "15m" in gg.index and "2h" in gg.index:
        drift.append(dict(target=t, model=m, error_drift_pp=gg.loc["2h", "WAPE"] - gg.loc["15m", "WAPE"],
                          mae_growth_x=gg.loc["2h", "MAE"] / gg.loc["15m", "MAE"]))
drift = pd.DataFrame(drift)
kpi.to_csv("outputs/kpi_by_horizon.csv", index=False); drift.to_csv("outputs/kpi_error_drift.csv", index=False)
lead.to_csv("outputs/kpi_lead_time.csv", index=False); met.to_csv("outputs/metrics_all.csv", index=False)

# ---------------------------------------------------------------- EDA stats
sales, red = grid["Sales Count"], grid["Redemption Count"]
eda = {}
eda["rows_raw"] = int(grid.observed.sum()); eda["rows_grid"] = int(len(grid))
eda["pct_intervals_missing"] = float(100 * (1 - grid.observed.mean()))
eda["period"] = [str(grid.index.min()), str(grid.index.max())]
eda["total_sales"] = int(sales.sum()); eda["total_redemptions"] = int(red.sum())
eda["max_sales_interval"] = [str(sales.idxmax()), int(sales.max())]
eda["max_red_interval"] = [str(red.idxmax()), int(red.max())]
eda["corr_sales_red"] = float(sales.corr(red))
eda["share_zero_sales_observed"] = float(((sales == 0) & (grid.observed == 1)).sum() / grid.observed.sum() * 100)
ccf = {L: float(sales.corr(red.shift(-L))) for L in range(-8, 9)}
eda["best_lag_sales_leads_red_min"] = int(max(ccf, key=ccf.get) * 15)
yr = grid.groupby(grid.index.year)[["Sales Count", "Redemption Count"]].sum()
eda["yearly"] = yr.astype(int).to_dict()
hd = grid[grid.index >= "2022-01-01"]
hour_prof = hd.groupby(hd.index.hour)["Sales Count"].mean()
eda["peak_hour_sales"] = int(hour_prof.idxmax())
mon = hd.groupby(hd.index.month)["Sales Count"].sum()
eda["peak_month_sales"] = int(mon.idxmax())
eda["weekend_vs_weekday_mean_sales_ratio"] = float(hd[hd.index.dayofweek >= 5]["Sales Count"].mean() / hd[hd.index.dayofweek < 5]["Sales Count"].mean())
json.dump(eda, open("outputs/eda_stats.json", "w"), indent=2, default=str)

# ---------------------------------------------------------------- figures
fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
yr.plot(ax=ax[0], marker="o", color=["#0072b2", "#d55e00"]); ax[0].set_title("Annual tickets (2025 partial: data ends 21 Dec)"); ax[0].set_xlabel("")
mm = grid.groupby([grid.index.year, grid.index.month])["Sales Count"].sum().unstack(0)
mm.loc[:, 2022:2024].plot(ax=ax[1], color=["#9aa0a6", "#56b4e9", "#0072b2"]); ax[1].set_title("Monthly sales (strong summer season)"); ax[1].set_xlabel("month")
plt.tight_layout(); plt.savefig("outputs/figures/eda_trend_season.png"); plt.close()

pv = hd.pivot_table(index=hd.index.dayofweek, columns=hd.index.hour, values="Sales Count", aggfunc="mean")
fig, ax = plt.subplots(figsize=(8, 3))
im = ax.imshow(pv.values, aspect="auto", cmap="viridis"); ax.set_yticks(range(7)); ax.set_yticklabels(["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"])
ax.set_xticks(range(0, 24, 2)); ax.set_xlabel("hour of day"); ax.set_title("Mean tickets sold per 15 min (2022-2025)"); ax.grid(False)
plt.colorbar(im, ax=ax); plt.tight_layout(); plt.savefig("outputs/figures/eda_hour_dow.png"); plt.close()

# horizon-wise error: WAPE by model
fig, axs = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
for a, t in zip(axs, C.TARGETS):
    for m in ORDER:
        g = met[(met.target == t) & (met.model == m)]
        g = g.assign(x=g.horizon.map(HNUM)).sort_values("x")
        if len(g):
            a.plot(g.x, g.WAPE, marker="o", label=m, color=PAL[m], lw=2 if m in ("XGBoost", "Prophet", "SARIMA") else 1.2)
    a.set_xscale("log"); a.set_xticks(list(HNUM.values())); a.set_xticklabels(list(HNUM)); a.set_title(f"{t}: WAPE by horizon (lower is better)"); a.set_xlabel("forecast horizon")
axs[0].set_ylabel("WAPE %"); axs[1].legend(fontsize=7, ncol=2)
plt.tight_layout(); plt.savefig("outputs/figures/horizon_error.png"); plt.close()

# forecast vs actual with band: best ML model, 1h, busiest test weekend
t, hz = "sales", "1h"
best = met[(met.target == t) & (met.horizon == hz)].sort_values("MAE").iloc[0].model
g = preds[(preds.target == t) & (preds.horizon == hz) & (preds.model == best)].set_index("origin").sort_index()
day = g.actual.resample("D").sum().idxmax(); w = g.loc[day: day + pd.Timedelta(days=2)]
fig, ax = plt.subplots(figsize=(11, 3.6))
ax.fill_between(w.index, w.lower, w.upper, color="#56b4e9", alpha=.3, label="90% band")
ax.plot(w.index, w.actual, color="#222", lw=1.2, label="actual (next-hour tickets)"); ax.plot(w.index, w.pred, color="#d55e00", lw=1.2, label=f"{best} forecast")
ax.set_title(f"Next-hour ticket sales: forecast vs actual, busiest test days from {day.date()}"); ax.legend(); plt.tight_layout()
plt.savefig("outputs/figures/forecast_vs_actual.png"); plt.close()

# MAE bar for 1h across models
fig, ax = plt.subplots(figsize=(8, 3.6))
g = met[(met.target == "sales") & (met.horizon == "1h")].set_index("model").reindex([m for m in ORDER if m in met.model.unique()])
g = g.dropna(subset=["MAE"]); ax.barh(g.index, g.MAE, color=[PAL[m] for m in g.index]); ax.invert_yaxis(); ax.set_title("Sales, 1-hour horizon: MAE (tickets)")
plt.tight_layout(); plt.savefig("outputs/figures/mae_1h_sales.png"); plt.close()

print(kpi[kpi.target == "sales"].pivot(index="model", columns="horizon", values="MAE").round(1))
print(drift.round(2)); print(lead.round(1)); print(json.dumps(eda, indent=1, default=str)[:1500])
