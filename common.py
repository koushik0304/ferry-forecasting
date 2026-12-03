"""Shared data preparation, feature engineering and metric helpers."""
import numpy as np
import pandas as pd

try:
    import holidays as _holidays
    _CA = _holidays.Canada(prov="ON")
except Exception:  # holidays package optional
    _CA = {}

TARGETS = {"sales": "Sales Count", "redemptions": "Redemption Count"}
HORIZONS = {"15m": 1, "30m": 2, "1h": 4, "2h": 8}   # horizon -> number of 15-min steps

# Time split (no shuffling)
TRAIN_START = "2022-01-01"     # post-COVID regime used for model fitting
TRAIN_END = "2025-03-31 23:45"
VAL_START, VAL_END = "2025-04-01", "2025-05-31 23:45"   # interval calibration
TEST_START = "2025-06-01"


def load_grid(path="data.csv"):
    """Load raw CSV -> strict, sorted 15-minute grid. Missing intervals = 0 tickets (flagged)."""
    df = pd.read_csv(path, parse_dates=["Timestamp"])
    df = df.sort_values("Timestamp").drop_duplicates("Timestamp")
    df = df.set_index("Timestamp")[["Sales Count", "Redemption Count"]]
    full = pd.date_range(df.index.min(), df.index.max(), freq="15min")
    grid = df.reindex(full)
    grid["observed"] = grid["Sales Count"].notna().astype(int)
    grid[["Sales Count", "Redemption Count"]] = grid[["Sales Count", "Redemption Count"]].fillna(0)
    grid.index.name = "Timestamp"
    return grid


def _win_sum(s, k):
    """sum of s over (t-k+1 .. t) at each t"""
    return s.rolling(k, min_periods=1).sum()


def build_features(grid, target_col, k):
    """Features known at origin t (end of last observed interval) for the window t+1..t+k.
    Returns (X, y) aligned on origin timestamps. y = tickets in the next k intervals."""
    s = grid[target_col]
    o = grid["Redemption Count" if target_col == "Sales Count" else "Sales Count"]
    X = pd.DataFrame(index=grid.index)
    for L in (0, 1, 2, 4, 8, 96, 672):                       # lag features (t, t-1, t-2, t-4, t-8, day, week)
        X[f"lag_{L}"] = s.shift(L)
    for L in (0, 1, 2, 4):
        X[f"other_lag_{L}"] = o.shift(L)
    for w in (4, 8, 96):                                       # rolling statistics
        r = s.rolling(w, min_periods=1)
        X[f"roll_mean_{w}"] = r.mean()
        X[f"roll_std_{w}"] = r.std().fillna(0)
        X[f"roll_max_{w}"] = r.max()
    X["other_roll_mean_8"] = o.rolling(8, min_periods=1).mean()
    # same window yesterday / last week (known at origin because k <= 96)
    cs = s.cumsum()
    fwd = cs.shift(-k) - cs                                    # sum of t+1..t+k
    X["prev_day_window"] = fwd.shift(96)
    X["prev_week_window"] = fwd.shift(672)
    # temporal encodings of the forecast window start
    ts = grid.index + pd.Timedelta(minutes=15)
    X["hour"] = ts.hour + ts.minute / 60.0
    X["hour_sin"] = np.sin(2 * np.pi * X["hour"] / 24)
    X["hour_cos"] = np.cos(2 * np.pi * X["hour"] / 24)
    X["dow"] = ts.dayofweek
    X["month"] = ts.month
    X["is_weekend"] = (ts.dayofweek >= 5).astype(int)
    X["is_holiday"] = [int(d in _CA) for d in ts.date]
    X["doy_sin"] = np.sin(2 * np.pi * ts.dayofyear / 365.25)
    X["doy_cos"] = np.cos(2 * np.pi * ts.dayofyear / 365.25)
    y = fwd
    return X, y


def metrics(y, p):
    y = np.asarray(y, float); p = np.asarray(p, float)
    err = p - y
    mae = np.mean(np.abs(err))
    rmse = np.sqrt(np.mean(err ** 2))
    mask = y > 0
    mape = np.mean(np.abs(err[mask]) / y[mask]) * 100 if mask.any() else np.nan
    wape = np.sum(np.abs(err)) / max(np.sum(np.abs(y)), 1e-9) * 100
    smape = np.mean(2 * np.abs(err) / np.maximum(np.abs(y) + np.abs(p), 1e-9)) * 100
    return dict(MAE=mae, RMSE=rmse, MAPE=mape, sMAPE=smape, WAPE=wape, Accuracy=100 - wape)


def calibrate_bands(pred_val, y_val, alpha=0.10, nbins=5):
    """Empirical (split-conformal-style) 90% bands as a function of predicted level."""
    pred_val = np.asarray(pred_val); res = np.asarray(y_val) - pred_val
    edges = np.unique(np.quantile(pred_val, np.linspace(0, 1, nbins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    idx = np.digitize(pred_val, edges[1:-1])
    lo, hi = [], []
    for b in range(len(edges) - 1):
        r = res[idx == b]
        if len(r) < 20:
            r = res
        lo.append(np.quantile(r, alpha / 2)); hi.append(np.quantile(r, 1 - alpha / 2))
    return dict(edges=edges, lo=np.array(lo), hi=np.array(hi))


def apply_bands(pred, bands):
    pred = np.asarray(pred)
    idx = np.digitize(pred, bands["edges"][1:-1])
    lower = np.maximum(pred + bands["lo"][idx], 0)
    upper = np.maximum(pred + bands["hi"][idx], pred)
    return lower, upper
