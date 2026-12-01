"""tsa_forecast.py - forecasting pipeline for daily TSA checkpoint passenger volumes (NUTDTS816 Group B).

Everything here uses only numpy, pandas and scikit-learn, so the notebook runs on a fresh Colab runtime with no extra installs.

Models (all forecast 1..30 days ahead from an origin T using data up to and including T):
  snaive364   benchmark: same weekday last year (value 364 days earlier)
  snaive7     secondary benchmark: same weekday in the most recent completed week(s)
  regar       classical: regression on weekday, annual Fourier terms and holiday windows with AR(p) errors
              (feasible GLS, log scale) - a "regression with ARIMA errors" model
  gbm         machine learning: gradient boosting (scikit-learn HistGradientBoosting) on the log change from the
              same day last year, after a recent-growth adjustment (so the trees never extrapolate a level)
"""
from __future__ import annotations
import numpy as np, pandas as pd
from dateutil.easter import easter
from sklearn.ensemble import HistGradientBoostingRegressor

H = 30                                   # forecast horizon (days)
LAG = 364                                # same weekday last year
Z80 = 1.2815515655446004                 # 80% two-sided normal quantile
STORM_DAYS = pd.to_datetime(["2026-01-24", "2026-01-25", "2026-01-26"])   # winter storm: disruption days (see report)

# --------------------------------------------------------------------------------------------- data
def load_data(path: str) -> pd.Series:
    """Read the raw TSA csv (Date, Numbers) or the cleaned csv (date, passengers); return a sorted daily Series."""
    df = pd.read_csv(path, dtype=str)
    if "Numbers" in df.columns:
        s = pd.Series(df["Numbers"].str.replace(",", "").astype(float).values,
                      index=pd.to_datetime(df["Date"], format="%m/%d/%Y"))
    else:
        s = pd.Series(df["passengers"].astype(float).values, index=pd.to_datetime(df["date"]))
    s = s.sort_index()
    assert s.index.is_unique, "duplicate dates"
    full = pd.date_range(s.index.min(), s.index.max(), freq="D")
    assert len(full) == len(s), "gaps in the daily index"
    s.index.freq = "D"; s.name = "passengers"
    return s

# --------------------------------------------------------------------------------------------- holidays
HOLIDAYS = ["newyear", "easter", "memorial", "july4", "labor", "thanksgiving", "christmas"]
def _holiday_dates(year: int) -> dict:
    d = {}
    d["newyear"] = pd.Timestamp(year, 1, 1)
    d["easter"] = pd.Timestamp(easter(year))
    may = pd.date_range(f"{year}-05-01", f"{year}-05-31"); d["memorial"] = may[may.dayofweek == 0][-1]
    d["july4"] = pd.Timestamp(year, 7, 4)
    sep = pd.date_range(f"{year}-09-01", f"{year}-09-30"); d["labor"] = sep[sep.dayofweek == 0][0]
    nov = pd.date_range(f"{year}-11-01", f"{year}-11-30"); d["thanksgiving"] = nov[nov.dayofweek == 3][3]
    d["christmas"] = pd.Timestamp(year, 12, 25)
    return d

def holiday_state(dates: pd.DatetimeIndex, window: int = 4):
    """For each date return (holiday id 1..7 or 0, offset in days -window..window). The nearest holiday wins."""
    years = range(dates.year.min() - 1, dates.year.max() + 2)
    hol = [(i + 1, ts) for y in years for i, name in enumerate(HOLIDAYS) for ts in [_holiday_dates(y)[name]]]
    ids = np.zeros(len(dates), dtype=int); off = np.zeros(len(dates), dtype=int); best = np.full(len(dates), 99)
    dv = dates.values.astype("datetime64[D]")
    for hid, ts in hol:
        delta = (dv - np.datetime64(ts.date(), "D")).astype(int)
        m = (np.abs(delta) <= window) & (np.abs(delta) < best)
        ids[m] = hid; off[m] = delta[m]; best[m] = np.abs(delta[m])
    return ids, off

# --------------------------------------------------------------------------------------------- classical model
def _design(dates: pd.DatetimeIndex, cols=None, K: int = 3, t0=None, trend: bool = False):
    """Design matrix: intercept, weekday dummies, annual Fourier terms, holiday-window dummies, storm dummy."""
    n = len(dates)
    X = {"const": np.ones(n)}
    for k in range(1, 7): X[f"dow{k}"] = (dates.dayofweek == k).astype(float)
    t = 2 * np.pi * dates.dayofyear.values / 365.25
    for k in range(1, K + 1):
        X[f"sin{k}"] = np.sin(k * t); X[f"cos{k}"] = np.cos(k * t)
    ids, off = holiday_state(dates)
    for hid in range(1, len(HOLIDAYS) + 1):
        for o in range(-4, 5):
            X[f"hol{hid}_{o}"] = ((ids == hid) & (off == o)).astype(float)
    X["storm"] = dates.isin(STORM_DAYS).astype(float)
    if trend: X["trend"] = (dates - t0).days.values / 365.25
    X = pd.DataFrame(X, index=dates)
    if cols is not None: X = X.reindex(columns=cols, fill_value=0.0)
    return X

def _ridge(X, y, pen):
    A = X.T @ X + np.diag(pen); return np.linalg.solve(A, X.T @ y)

def _fit_ar(e, pmax=14):
    best = None
    for p in range(1, pmax + 1):
        Y = e[p:]; Z = np.column_stack([e[p - i - 1: len(e) - i - 1] for i in range(p)])
        phi = np.linalg.lstsq(Z, Y, rcond=None)[0]; r = Y - Z @ phi; s2 = r @ r / len(Y)
        aic = len(Y) * np.log(s2) + 2 * p
        if best is None or aic < best[0]: best = (aic, phi, s2)
    return best[1], best[2]

def fit_regar(y: pd.Series, start: str = "2022-03-01", pmax: int = 14, lam: float = 3.0, trend: bool = True, window: int | None = 730):
    """Regression with AR(p) errors on log(passengers), by iterated feasible GLS (Cochrane-Orcutt). Returns a model dict."""
    ys = y[start:]
    if window is not None: ys = ys.iloc[-window:]                  # rolling window: the latest `window` days only
    t0 = ys.index[-1]
    X = _design(ys.index, t0=t0, trend=trend); cols = list(X.columns)
    keep = [c for c in cols if X[c].abs().sum() > 0 or c == "const"]; X = X[keep]
    Xv, yv = X.values, np.log(ys.values)
    pen = np.array([0.0 if (c.startswith(("const", "dow", "sin", "cos", "trend"))) else lam for c in keep])
    beta = _ridge(Xv, yv, pen)
    for _ in range(3):
        e = yv - Xv @ beta
        phi, s2 = _fit_ar(e, pmax); p = len(phi)
        ystar = yv[p:] - sum(phi[i] * yv[p - i - 1: len(yv) - i - 1] for i in range(p))
        Xstar = Xv[p:] - sum(phi[i] * Xv[p - i - 1: len(yv) - i - 1] for i in range(p))
        beta = _ridge(Xstar, ystar, pen)
    e = yv - Xv @ beta
    return {"cols": keep, "beta": beta, "phi": phi, "sigma2": s2, "last_e": e[-p:][::-1].copy(), "end": ys.index[-1], "trend": trend, "t0": t0}

def forecast_regar(m: dict, h: int = H):
    dates = pd.date_range(m["end"] + pd.Timedelta(days=1), periods=h, freq="D")
    mu = _design(dates, m["cols"], t0=m["t0"], trend=m["trend"]).values @ m["beta"]
    phi, p = m["phi"], len(m["phi"]); hist = list(m["last_e"]); ehat = []
    for _ in range(h):
        nxt = float(np.dot(phi, hist[:p])); ehat.append(nxt); hist.insert(0, nxt)
    psi = [1.0]
    for j in range(1, h):
        psi.append(sum(phi[i] * psi[j - i - 1] for i in range(min(j, p))))
    sd = np.sqrt(m["sigma2"] * np.cumsum(np.square(psi)))
    f = mu + np.array(ehat)
    return pd.DataFrame({"fc": np.exp(f), "lo": np.exp(f - Z80 * sd), "hi": np.exp(f + Z80 * sd)}, index=dates)

# --------------------------------------------------------------------------------------------- machine-learning model
class GBMBuilder:
    """Feature builder for the gradient-boosting model. All features for (origin i, horizon h) use data up to day i only."""
    def __init__(self, y: pd.Series):
        self.y = y.values.astype(float); self.idx = y.index; self.ly = np.log(self.y)
        ids, off = holiday_state(self.idx); self.hid, self.hoff = ids, off
        self.dow = self.idx.dayofweek.values; self.doy = self.idx.dayofyear.values
        self.cs = np.concatenate([[0], np.cumsum(self.y)])           # prefix sums for window means

    def wmean(self, end, w):                                         # mean of y[end-w+1 .. end]
        return (self.cs[end + 1] - self.cs[end + 1 - w]) / w

    def _future_attrs(self, dates):
        ids, off = holiday_state(dates); return dates.dayofweek.values, dates.dayofyear.values, ids, off

    def make(self, origins, horizons=range(1, H + 1), with_target=True):
        o = np.repeat(np.asarray(origins), len(horizons)); h = np.tile(np.asarray(list(horizons)), len(origins)); j = o + h
        drift28 = np.log(self.wmean_vec(o, 28)) - np.log(self.wmean_vec(o - LAG, 28))
        drift7 = np.log(self.wmean_vec(o, 7)) - np.log(self.wmean_vec(o - LAG, 7))
        jl = j - LAG
        ly_ = self.ly[jl]
        loc = np.log(np.median(np.stack([self.y[jl - 14], self.y[jl - 7], self.y[jl + 7], self.y[jl + 14]]), axis=0))
        ly_rel = ly_ - loc
        # attributes of the target date j (may lie beyond the observed index)
        tdates = self.idx[0] + pd.to_timedelta(j, unit="D")
        dow, doy, hid, hoff = self._future_attrs(pd.DatetimeIndex(tdates))
        X = np.column_stack([h, dow, doy, hid, hoff, self.hid[jl], self.hoff[jl], drift28, drift7, ly_rel])
        base = ly_ + drift28                                          # log of the growth-adjusted seasonal-naive forecast
        out = {"X": X, "base": base, "j": j, "o": o, "h": h}
        if with_target:                                              # targets beyond the last observed day are NaN (never used for fitting)
            z = np.full(len(j), np.nan); ok = j < len(self.ly); z[ok] = self.ly[j[ok]] - base[ok]; out["z"] = z
        return out

    def wmean_vec(self, end, w):
        return (self.cs[end + 1] - self.cs[end + 1 - w]) / w

GBM_FEATURES = ["h", "dow", "doy", "hol_id", "hol_off", "hol_id_ly", "hol_off_ly", "drift28", "drift7", "ly_rel"]
GBM_CAT = [False, True, False, True, False, True, False, False, False, False]

# Frozen on validation origins in 2023 (all before the first evaluation origin, 2024-01-01); see the notebook, section 5.
GBM_PARAMS = dict(max_iter=30, learning_rate=0.05, max_depth=3, min_samples_leaf=200, l2_regularization=1.0)

def _gbm(loss="squared_error", q=None, n_iter=None):
    kw = dict(GBM_PARAMS); kw.update(loss=loss, categorical_features=GBM_CAT, early_stopping=False, random_state=0)
    if n_iter is not None: kw["max_iter"] = n_iter
    if q is not None: kw["quantile"] = q
    return HistGradientBoostingRegressor(**kw)

def fit_gbm(builder: GBMBuilder, T: int, train_start: str = "2022-04-01", origin_start: str = "2022-03-01", step: int = 3, quantiles: bool = True):
    """Fit the mean model (and, optionally, 10% / 90% quantile models) for the log deviation from the growth-adjusted seasonal naive.
    Only targets observed by day T are used."""
    i0 = builder.idx.get_loc(pd.Timestamp(origin_start)); lo_t = builder.idx.get_loc(pd.Timestamp(train_start))
    origins = np.arange(i0, T - 1, step)
    d = builder.make(origins)
    ok = (d["j"] <= T) & (d["j"] >= lo_t) & ~np.isin(builder.idx[np.minimum(d["j"], len(builder.idx) - 1)], STORM_DAYS)
    ok &= ~np.isin(builder.idx[d["j"] - LAG], STORM_DAYS)
    Xtr, ztr = d["X"][ok], d["z"][ok]
    out = {"mean": _gbm().fit(Xtr, ztr), "n": int(ok.sum())}
    if quantiles:
        out["q10"] = _gbm("quantile", 0.10, 150).fit(Xtr, ztr); out["q90"] = _gbm("quantile", 0.90, 150).fit(Xtr, ztr)
    return out

def forecast_gbm(builder: GBMBuilder, models: dict, T: int, h: int = H):
    d = builder.make([T], range(1, h + 1), with_target=False)
    zm, z10, z90 = models["mean"].predict(d["X"]), models["q10"].predict(d["X"]), models["q90"].predict(d["X"])
    lo_z, hi_z = np.minimum(z10, z90), np.maximum(z10, z90)
    dates = builder.idx[T] + pd.to_timedelta(np.arange(1, h + 1), unit="D")
    return pd.DataFrame({"fc": np.exp(d["base"] + zm), "lo": np.exp(d["base"] + np.minimum(lo_z, zm)),
                         "hi": np.exp(d["base"] + np.maximum(hi_z, zm))}, index=dates)

CAL_DAYS = 90
H_BINS = [(1, 7), (8, 14), (15, 22), (23, 30)]
def forecast_gbm_cal(builder: GBMBuilder, final_models: dict, T: int, h: int = H):
    """Same point forecast as forecast_gbm, but 80% intervals from the empirical 10%/90% quantiles of the log residuals of a model
    trained only on targets up to T-90 and scored on the 90 days before T (split-conformal style, by horizon bin)."""
    A = fit_gbm(builder, T - CAL_DAYS, quantiles=False)
    o = np.arange(T - CAL_DAYS - H, T); d = builder.make(o)
    keep = (d["j"] > T - CAL_DAYS) & (d["j"] <= T)
    res = d["z"][keep] - A["mean"].predict(d["X"][keep]); hh = d["h"][keep]
    dd = builder.make([T], range(1, h + 1), with_target=False); zm = final_models["mean"].predict(dd["X"])
    lo = np.empty(h); hi = np.empty(h)
    for a, b in H_BINS:
        q10, q90 = np.quantile(res[(hh >= a) & (hh <= b)], [0.1, 0.9])
        for k in range(a, b + 1): lo[k - 1] = q10; hi[k - 1] = q90
    dates = builder.idx[T] + pd.to_timedelta(np.arange(1, h + 1), unit="D")
    return pd.DataFrame({"fc": np.exp(dd["base"] + zm), "lo": np.exp(dd["base"] + zm + lo), "hi": np.exp(dd["base"] + zm + hi)}, index=dates)

def forecast_snaive364g(builder: GBMBuilder, T: int, h: int = H, nerr: int = 365):
    """Seasonal naive (364) scaled by the recent year-on-year growth of the last 28 days; the same 'growth-adjusted' baseline the
    gradient-boosting model starts from. 80% intervals: empirical quantiles of its log errors by horizon over the last nerr target days."""
    o = np.arange(T - nerr - H, T); d = builder.make(o)
    keep = (d["j"] > T - nerr) & (d["j"] <= T)
    dd = builder.make([T], range(1, h + 1), with_target=False)
    lo = np.empty(h); hi = np.empty(h)
    for k in range(1, h + 1):
        q10, q90 = np.quantile(d["z"][keep & (d["h"] == k)], [0.1, 0.9]); lo[k - 1] = q10; hi[k - 1] = q90
    dates = builder.idx[T] + pd.to_timedelta(np.arange(1, h + 1), unit="D")
    return pd.DataFrame({"fc": np.exp(dd["base"]), "lo": np.exp(dd["base"] + lo), "hi": np.exp(dd["base"] + hi)}, index=dates)

# --------------------------------------------------------------------------------------------- benchmarks
def forecast_snaive364(y: pd.Series, T: int, h: int = H, nerr: int = 365):
    """Value 364 days earlier; 80% interval from the empirical 10%/90% quantiles of log(y_t / y_{t-364}) over the last nerr days."""
    v = y.values; idx = y.index
    err = np.log(v[T - nerr + 1: T + 1] / v[T - nerr + 1 - LAG: T + 1 - LAG])
    q10, q90 = np.quantile(err, [0.1, 0.9])
    dates = idx[T] + pd.to_timedelta(np.arange(1, h + 1), unit="D"); base = np.array([v[T + k - LAG] for k in range(1, h + 1)])
    return pd.DataFrame({"fc": base, "lo": base * np.exp(q10), "hi": base * np.exp(q90)}, index=dates)

def forecast_snaive7(y: pd.Series, T: int, h: int = H, nerr: int = 365):
    """Same weekday in the latest completed week(s): lag 7*ceil(h/7); interval from empirical quantiles of the same lag's recent errors."""
    v = y.values; idx = y.index; rows = []
    for k in range(1, h + 1):
        lag = 7 * int(np.ceil(k / 7))
        err = np.log(v[T - nerr + 1: T + 1] / v[T - nerr + 1 - lag: T + 1 - lag]); q10, q90 = np.quantile(err, [0.1, 0.9])
        b = v[T + k - lag]; rows.append((b, b * np.exp(q10), b * np.exp(q90)))
    dates = idx[T] + pd.to_timedelta(np.arange(1, h + 1), unit="D")
    return pd.DataFrame(rows, columns=["fc", "lo", "hi"], index=dates)

# --------------------------------------------------------------------------------------------- rolling-origin evaluation
MODELS = ["snaive364", "snaive7", "snaive364g", "regar", "gbm", "gbmcal"]

def origin_grid(y: pd.Series, first="2024-01-01", step=10, h=H):
    i0 = y.index.get_loc(pd.Timestamp(first)); last = len(y) - 1 - h
    return list(range(i0, last + 1, step))

def run_backtest(y: pd.Series, origins=None, verbose=True, models=MODELS):
    """Rolling-origin evaluation with an expanding window; every model is scored on exactly the same origins and horizons."""
    import time
    origins = origin_grid(y) if origins is None else origins
    builder = GBMBuilder(y); rows = []; t0 = time.time()
    for n, T in enumerate(origins):
        fcs = {"snaive364": forecast_snaive364(y, T), "snaive7": forecast_snaive7(y, T)}
        if "regar" in models: fcs["regar"] = forecast_regar(fit_regar(y.iloc[: T + 1]))
        fcs["snaive364g"] = forecast_snaive364g(builder, T)
        if "gbm" in models or "gbmcal" in models:
            gm = fit_gbm(builder, T); fcs["gbm"] = forecast_gbm(builder, gm, T); fcs["gbmcal"] = forecast_gbm_cal(builder, gm, T)
        for name, f in fcs.items():
            if name not in models: continue
            actual = y.reindex(f.index).values
            rows.append(pd.DataFrame({"origin": y.index[T], "h": np.arange(1, H + 1), "date": f.index, "model": name, "actual": actual,
                                      "fc": f["fc"].values, "lo": f["lo"].values, "hi": f["hi"].values}))
        if verbose and (n % 10 == 0 or n == len(origins) - 1):
            print(f"origin {n + 1}/{len(origins)} ({y.index[T].date()})  elapsed {time.time() - t0:.0f}s", flush=True)
    return pd.concat(rows, ignore_index=True)

def mase_scale(y: pd.Series, start="2023-01-01", end="2023-12-31", m=7):
    """MASE denominator: in-sample MAE of the weekly seasonal naive (lag 7) over a fixed pre-evaluation year."""
    s = y[start:end]; full = y[:end]
    return float(np.mean(np.abs(full.values[m:] - full.values[:-m])[len(full) - len(s) - m:]))

def summarise(bt: pd.DataFrame, scale: float):
    bt = bt.copy(); e = bt["actual"] - bt["fc"]
    bt["ae"] = e.abs(); bt["ape"] = bt["ae"] / bt["actual"]; bt["cover"] = ((bt["actual"] >= bt["lo"]) & (bt["actual"] <= bt["hi"])).astype(float)
    bt["width"] = (bt["hi"] - bt["lo"]) / bt["actual"]
    bt["mase_term"] = bt["ae"] / scale
    return bt
