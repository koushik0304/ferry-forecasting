"""Toronto Island Ferry - short-term ticket demand forecasting dashboard (Streamlit)."""
import os, datetime as dt
import numpy as np, pandas as pd, streamlit as st
import plotly.graph_objects as go
import common as C

st.set_page_config(page_title="Ferry Demand Forecast", page_icon="⛴️", layout="wide")
HERE = os.path.dirname(os.path.abspath(__file__))
P = lambda *a: os.path.join(HERE, *a)
HNUM = {"15m": 15, "30m": 30, "1h": 60, "2h": 120}
ORDER = ["Naive", "Moving Average", "Seasonal Naive (1 week)", "Linear Regression", "Random Forest",
         "Gradient Boosting", "XGBoost", "SARIMA", "Prophet"]


@st.cache_data(show_spinner=False)
def load():
    preds = pd.read_parquet(P("outputs", "test_predictions_all.parquet"))
    met = pd.read_csv(P("outputs", "kpi_by_horizon.csv"))
    drift = pd.read_csv(P("outputs", "kpi_error_drift.csv"))
    lead = pd.read_csv(P("outputs", "kpi_lead_time.csv"))
    recent = pd.read_parquet(P("outputs", "recent_grid.parquet"))
    return preds, met, drift, lead, recent


preds, met, drift, lead, recent = load()

st.title("⛴️ Toronto Island Ferry: Short-Term Ticket Demand Forecast")
st.caption("Forecasts the number of tickets in the next 15 min to 2 h, with 90% uncertainty bands. "
           "Models were trained on 2022 to Mar 2025 and evaluated on a held-out test period (Jun to Dec 2025).")

with st.sidebar:
    st.header("Controls")
    target = st.radio("Series", ["sales", "redemptions"], format_func=str.title)
    horizon = st.select_slider("Forecast horizon", options=list(HNUM), value="1h")
    avail = [m for m in ORDER if ((preds.target == target) & (preds.horizon == horizon) & (preds.model == m)).any()]
    model = st.selectbox("Model", avail, index=avail.index("XGBoost") if "XGBoost" in avail else 0)
    compare = st.multiselect("Overlay other models", [m for m in avail if m != model], default=[])
    if horizon in ("15m", "30m"):
        st.info("SARIMA is evaluated at 1 h and 2 h only (hourly series).")

tab1, tab2, tab3, tab4 = st.tabs(["Predicted vs actual", "Model comparison", "Next 2 hours (latest data)", "KPIs"])

# ------------------------------------------------------------------ tab 1
with tab1:
    sel = preds[(preds.target == target) & (preds.horizon == horizon) & (preds.model == model)].set_index("origin").sort_index()
    dmin, dmax = sel.index.min().date(), sel.index.max().date()
    c1, c2, c3 = st.columns([1, 1, 2])
    day = c1.date_input("Date", value=dt.date(2025, 7, 19) if dmin <= dt.date(2025, 7, 19) <= dmax else dmax, min_value=dmin, max_value=dmax)
    tm = c2.time_input("Time (forecast origin)", value=dt.time(12, 0), step=900)
    span = c3.radio("View", ["Selected day", "3 days"], horizontal=True)
    start = pd.Timestamp(day)
    end = start + pd.Timedelta(days=1 if span == "Selected day" else 3)
    w = sel.loc[start:end - pd.Timedelta(minutes=1)]
    if w.empty:
        st.warning("No forecasts for this date (SARIMA/Prophet cover the test period only).")
    else:
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=w.index, y=w.upper, line=dict(width=0), showlegend=False, hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=w.index, y=w.lower, fill="tonexty", fillcolor="rgba(0,114,178,.18)", line=dict(width=0), name="90% interval"))
        fig.add_trace(go.Scatter(x=w.index, y=w.actual, name="Actual", line=dict(color="#222", width=2)))
        fig.add_trace(go.Scatter(x=w.index, y=w.pred, name=f"{model} forecast", line=dict(color="#d55e00", width=2)))
        for m in compare:
            o = preds[(preds.target == target) & (preds.horizon == horizon) & (preds.model == m)].set_index("origin").sort_index().loc[start:end - pd.Timedelta(minutes=1)]
            fig.add_trace(go.Scatter(x=o.index, y=o.pred, name=m, line=dict(width=1.3, dash="dot")))
        origin = pd.Timestamp(dt.datetime.combine(day, tm))
        if origin in w.index:
            fig.add_vline(x=origin, line_dash="dash", line_color="#888")
        fig.update_layout(height=420, margin=dict(l=10, r=10, t=30, b=10), yaxis_title=f"Tickets in next {horizon}",
                          legend=dict(orientation="h", y=1.1), hovermode="x unified")
        st.plotly_chart(fig, width="stretch")
        if origin in w.index:
            r = w.loc[origin]
            k1, k2, k3, k4 = st.columns(4)
            k1.metric("Forecast", f"{r.pred:.0f}"); k2.metric("Actual", f"{r.actual:.0f}", delta=f"{r.pred - r.actual:+.0f} error", delta_color="off")
            k3.metric("90% interval", f"{r.lower:.0f} to {r.upper:.0f}"); k4.metric("Inside interval", "Yes" if r.lower <= r.actual <= r.upper else "No")
        else:
            st.caption("Pick a time with a forecast on this date (SARIMA only forecasts on the hour).")
        m_ = C.metrics(w.actual, w.pred)
        st.caption(f"Window MAE {m_['MAE']:.1f} · RMSE {m_['RMSE']:.1f} · Accuracy {m_['Accuracy']:.1f}% · "
                   f"Interval coverage {100*((w.actual>=w.lower)&(w.actual<=w.upper)).mean():.0f}%")

# ------------------------------------------------------------------ tab 2
with tab2:
    metric = st.selectbox("Metric", ["MAE", "RMSE", "MAPE", "WAPE", "Accuracy"], index=0)
    g = met[met.target == target].pivot(index="model", columns="horizon", values=metric).reindex(ORDER).dropna(how="all")
    g = g[[h for h in HNUM if h in g.columns]]
    st.dataframe(g.round(2), width="stretch")
    fig = go.Figure()
    for m in g.index:
        fig.add_trace(go.Scatter(x=[HNUM[h] for h in g.columns], y=g.loc[m].values, mode="lines+markers", name=m, connectgaps=True))
    fig.update_xaxes(type="log", tickvals=list(HNUM.values()), ticktext=list(HNUM), title="Forecast horizon")
    fig.update_layout(height=420, yaxis_title=metric, margin=dict(l=10, r=10, t=20, b=10))
    st.plotly_chart(fig, width="stretch")
    st.caption("MAPE is computed only on windows with at least one actual ticket and is inflated by quiet periods; WAPE and MAE are more robust. "
               "Lower is better except Accuracy (100 minus WAPE).")

# ------------------------------------------------------------------ tab 3
with tab3:
    st.subheader("Forecast from the most recent data")
    st.caption(f"Latest observed interval ends {recent.index.max():%Y-%m-%d %H:%M}. XGBoost forecasts for the next windows; bands are calibrated on held-out residuals.")
    try:
        from xgboost import XGBRegressor
        rows = []
        for hname, k in C.HORIZONS.items():
            X, _ = C.build_features(recent, C.TARGETS[target], k)
            x = X.iloc[[-1]]
            mdl = XGBRegressor(); mdl.load_model(P("models", f"xgb_{target}_{hname}.json"))
            p = float(max(mdl.predict(x)[0], 0))
            ref = preds[(preds.target == target) & (preds.horizon == hname) & (preds.model == "XGBoost")]
            b = C.calibrate_bands(ref.pred.values, ref.actual.values)
            lo, hi = C.apply_bands(np.array([p]), b)
            rows.append(dict(Horizon=hname, Forecast=round(p), Lower=round(float(lo[0])), Upper=round(float(hi[0]))))
        df = pd.DataFrame(rows)
        st.dataframe(df, hide_index=True, width="stretch")
        fig = go.Figure()
        fig.add_trace(go.Bar(x=df.Horizon, y=df.Forecast, error_y=dict(type="data", symmetric=False, array=df.Upper - df.Forecast, arrayminus=df.Forecast - df.Lower), marker_color="#0072b2"))
        fig.update_layout(height=340, yaxis_title="Tickets in the next window", margin=dict(l=10, r=10, t=20, b=10))
        st.plotly_chart(fig, width="stretch")
        hist = recent[C.TARGETS[target]].iloc[-96:]
        st.line_chart(hist, height=200)
        st.caption("Last 24 hours of actual tickets per 15 minutes. The dataset ends on 2025-12-21, so this is a demonstration of the live workflow on the latest available data.")
    except Exception as e:
        st.error(f"Live forecast unavailable: {e}")

# ------------------------------------------------------------------ tab 4
with tab4:
    st.subheader("Key performance indicators")
    k = met[(met.target == target) & (met.horizon == horizon)].set_index("model").reindex(ORDER).dropna(subset=["MAE"])
    show = k[["Accuracy", "peak_miss_rate", "band_width", "coverage90", "MAE"]].rename(columns={
        "Accuracy": "Forecast accuracy %", "peak_miss_rate": "Peak miss rate %", "band_width": "90% band width (tickets)",
        "coverage90": "Band coverage %", "MAE": "MAE"})
    st.dataframe(show.round(1), width="stretch")
    c1, c2 = st.columns(2)
    c1.markdown("**Error drift** (WAPE at 2 h minus WAPE at 15 min, percentage points)")
    c1.dataframe(drift[drift.target == target].set_index("model")[["error_drift_pp", "mae_growth_x"]].round(2), width="stretch")
    c2.markdown("**Forecast lead time** for spike onsets (top 5% of 15-min intervals)")
    c2.dataframe(lead[lead.target == target].set_index("model")[["n_events", "detected_pct", "mean_lead_min", "mean_lead_when_detected"]].round(1), width="stretch")
