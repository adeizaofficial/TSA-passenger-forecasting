
analysis.py
100%
"""analysis.py - tables and figures for the rolling-origin evaluation (uses the long backtest table from tsa_forecast.run_backtest)."""
import numpy as np, pandas as pd
import matplotlib
try:                                   # inside Jupyter/Colab keep the inline backend so plots display
    get_ipython()                      # noqa: F821
except NameError:                      # plain scripts: draw off-screen and only save files
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import tsa_forecast as tf

NAMES = {"snaive364": "Seasonal naive (364 d), benchmark", "snaive7": "Seasonal naive (7 d)",
         "snaive364g": "Growth-adjusted seasonal naive", "regar": "Regression + AR errors (classical)",
         "gbm": "Gradient boosting (ML)", "gbmcal": "Gradient boosting, calibrated intervals"}
COL = {"snaive364": "#6b6b6b", "snaive7": "#b9b9b9", "snaive364g": "#1f77b4", "regar": "#ff7f0e", "gbm": "#2ca02c", "gbmcal": "#2ca02c"}
PLOT_MODELS = ["snaive364", "snaive7", "snaive364g", "regar", "gbm"]

def style():
    plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": .3, "axes.spines.top": False, "axes.spines.right": False,
                         "font.size": 9, "axes.titlesize": 10})

def overall_table(s: pd.DataFrame) -> pd.DataFrame:
    g = s.groupby("model").agg(MAE=("ae", "mean"), MAPE=("ape", "mean"), MASE=("mase_term", "mean"), cov80=("cover", "mean"),
                                width=("width", "mean"), bias=("actual", "size"))
    g["bias"] = s.assign(err=s["actual"] - s["fc"]).groupby("model")["err"].mean()
    g["MAE vs benchmark"] = g["MAE"] / g.loc["snaive364", "MAE"] - 1
    return g.loc[tf.MODELS]

def by_horizon(s: pd.DataFrame, models=PLOT_MODELS + ["gbmcal"]) -> pd.DataFrame:
    return s[s.model.isin(models)].groupby(["model", "h"]).agg(MAE=("ae", "mean"), MAPE=("ape", "mean"), MASE=("mase_term", "mean"),
                                                                 cov80=("cover", "mean")).reset_index()

def weekly_totals(bt: pd.DataFrame) -> pd.DataFrame:
    """Accuracy of 7-day totals by lead week (days 1-7, 8-14, 15-21, 22-28 after the origin)."""
    d = bt[bt.h <= 28].copy(); d["week"] = (d.h - 1) // 7 + 1
    w = d.groupby(["model", "origin", "week"]).agg(actual=("actual", "sum"), fc=("fc", "sum")).reset_index()
    w["ape"] = (w.actual - w.fc).abs() / w.actual; w["err"] = w.actual - w.fc
    return w.groupby(["model", "week"]).agg(MAPE=("ape", "mean"), MAE=("err", lambda x: x.abs().mean()), bias=("err", "mean")).reset_index()

def origin_mae(s: pd.DataFrame) -> pd.DataFrame:
    return s.groupby(["model", "origin"])["ae"].mean().unstack(0)

def block_bootstrap_diff(a: np.ndarray, b: np.ndarray, block=3, n=4000, seed=0):
    """Mean of (a - b) over origins with a moving-block bootstrap 95% interval (neighbouring origins share days)."""
    d = np.asarray(a) - np.asarray(b); k = len(d); rng = np.random.default_rng(seed)
    nb = int(np.ceil(k / block)); starts = rng.integers(0, k - block + 1, size=(n, nb))
    idx = (starts[:, :, None] + np.arange(block)[None, None, :]).reshape(n, -1)[:, :k]
    m = d[idx].mean(axis=1)
    return d.mean(), np.quantile(m, 0.025), np.quantile(m, 0.975)

def day_types(dates: pd.DatetimeIndex) -> pd.Series:
    ids, off = tf.holiday_state(dates)
    t = np.where(ids > 0, "holiday window (+/-4 days)", "ordinary day")
    t = np.where(dates.isin(tf.STORM_DAYS), "winter storm (24-26 Jan 2026)", t)
    return pd.Series(t, index=dates)

def error_by_type(s: pd.DataFrame, models=("snaive364", "snaive364g", "regar", "gbm")) -> pd.DataFrame:
    d = s[s.model.isin(models)].copy()
    d["type"] = day_types(pd.DatetimeIndex(d["date"])).values
    g = d.groupby(["type", "model"]).agg(MAE=("ae", "mean"), MAPE=("ape", "mean"), n=("ae", "size")).reset_index()
    share = d.groupby(["model", "type"])["ae"].sum().groupby(level=0).transform(lambda x: x / x.sum()).rename("share").reset_index()
    return g.merge(share, on=["model", "type"])

def worst_days(s: pd.DataFrame, model: str, k=10) -> pd.DataFrame:
    d = s[s.model == model].copy(); d["err"] = d["actual"] - d["fc"]
    g = d.groupby("date").agg(actual=("actual", "first"), mean_fc=("fc", "mean"), mean_err=("err", "mean"), mean_ape=("ape", "mean"), n_origins=("fc", "size"))
    g["dow"] = g.index.day_name().str[:3]; g["type"] = day_types(g.index).values
    return g.sort_values("mean_ape", ascending=False).head(k)

# ----------------------------------------------------------------------------------------------- figures
def fig_overview(y: pd.Series):
    style(); fig, ax = plt.subplots(figsize=(7.2, 2.7))
    ax.plot(y.index, y / 1e6, color="#c9c9c9", lw=.5, label="Daily")
    ax.plot(y.index, y.rolling(7).mean() / 1e6, color="#1f77b4", lw=1.1, label="7-day mean")
    ax.axvspan(pd.Timestamp("2020-03-01"), pd.Timestamp("2022-02-28"), color="#d62728", alpha=.10, label="Pandemic break (excluded from training)")
    ax.axvspan(pd.Timestamp("2024-01-01"), y.index[-1], color="#2ca02c", alpha=.08, label="Evaluation window")
    ax.set_ylabel("Passengers (millions/day)"); ax.legend(fontsize=7, ncol=2, loc="upper left", frameon=False); ax.set_title("TSA checkpoint passengers, daily, 1 Jan 2019 to 5 Nov 2026")
    fig.tight_layout(); return fig

def fig_structure(y: pd.Series):
    style(); fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.5))
    w = y["2024":]; wd = (w.groupby(w.index.dayofweek).mean() / w.mean())
    ax[0].bar(["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"], wd.values, color="#1f77b4"); ax[0].axhline(1, color="k", lw=.7)
    ax[0].set_ylim(0.8, 1.12); ax[0].set_title("Weekday profile (2024-26)\nratio to mean"); ax[0].tick_params(axis="x", labelsize=7)
    for yr in (2022, 2023, 2024, 2025):
        m = y[str(yr)].resample("MS").mean() / 1e6; ax[1].plot(range(1, 13), m.values, marker="o", ms=2.5, lw=1, label=str(yr))
    ax[1].set_xticks(range(1, 13, 2)); ax[1].set_title("Annual pattern: monthly mean\n(millions/day)"); ax[1].legend(fontsize=6.5, frameon=False)
    for yr, c in zip((2022, 2023, 2024, 2025), ("#bbbbbb", "#999999", "#1f77b4", "#d62728")):
        th = tf._holiday_dates(yr)["thanksgiving"]; seg = y[th - pd.Timedelta(days=7): th + pd.Timedelta(days=7)] / 1e6
        ax[2].plot(np.arange(-7, 8), seg.values, marker="o", ms=2.5, lw=1, color=c, label=str(yr))
    ax[2].set_title("Thanksgiving window\n(day 0 = Thanksgiving)"); ax[2].legend(fontsize=6.5, frameon=False)
    fig.tight_layout(); return fig

def fig_horizon(hz: pd.DataFrame):
    style(); fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.6))
    for m in PLOT_MODELS:
        d = hz[hz.model == m]; ax[0].plot(d.h, d.MASE, color=COL[m], lw=1.6 if m in ("snaive364", "snaive364g", "gbm") else 1.1, label=NAMES[m])
        ax[1].plot(d.h, d.cov80 * 100, color=COL[m], lw=1.6 if m in ("snaive364", "snaive364g", "gbm") else 1.1)
    d = hz[hz.model == "gbmcal"]; ax[1].plot(d.h, d.cov80 * 100, color=COL["gbm"], ls="--", lw=1.1)
    ax[1].axhline(80, color="k", lw=.8, ls=":"); ax[1].set_ylim(40, 100)
    ax[0].set_xlabel("Horizon (days ahead)"); ax[1].set_xlabel("Horizon (days ahead)")
    ax[0].set_title("MASE by horizon (lower is better)"); ax[1].set_title("Coverage of 80% intervals (%)\n(dashed: GBM, calibrated)")
    fig.legend(*ax[0].get_legend_handles_labels(), loc="lower center", ncol=3, fontsize=6.8, frameon=False)
    fig.tight_layout(rect=(0, 0.14, 1, 1)); return fig

def fig_example(y: pd.Series, bt: pd.DataFrame, origin: str):
    style(); o = bt[(bt.origin == pd.Timestamp(origin))]; fig, ax = plt.subplots(figsize=(7.2, 2.8))
    hist = y[pd.Timestamp(origin) - pd.Timedelta(days=21): pd.Timestamp(origin)] / 1e6; ax.plot(hist.index, hist.values, color="k", lw=1)
    act = o[o.model == "snaive364"].set_index("date")["actual"] / 1e6; ax.plot(act.index, act.values, color="k", lw=1.4, marker="o", ms=2.5, label="Actual")
    for m, lab in (("snaive364g", "Growth-adjusted seasonal naive"), ("gbm", "Gradient boosting")):
        d = o[o.model == m].set_index("date"); ax.plot(d.index, d.fc / 1e6, color=COL[m], lw=1.4, label=lab)
        if m == "snaive364g": ax.fill_between(d.index, d.lo / 1e6, d.hi / 1e6, color=COL[m], alpha=.18, lw=0, label="80% interval (growth-adjusted)")
    d = o[o.model == "snaive364"].set_index("date"); ax.plot(d.index, d.fc / 1e6, color=COL["snaive364"], lw=1, ls="--", label="Seasonal naive (364 d)")
    ax.set_ylabel("Passengers (millions/day)"); ax.legend(fontsize=6.8, ncol=2, frameon=False, loc="upper left"); ax.set_title(f"One 30-day forecast, origin {origin}")
    fig.tight_layout(); return fig

def fig_failure(et: pd.DataFrame):
    style(); fig, ax = plt.subplots(figsize=(3.5, 2.6)); types = ["ordinary day", "holiday window (+/-4 days)", "winter storm (24-26 Jan 2026)"]
    models = ["snaive364", "snaive364g", "regar", "gbm"]; wdt = 0.2
    for i, m in enumerate(models):
        v = [et[(et.type == t) & (et.model == m)]["MAPE"].values[0] * 100 for t in types]
        ax.bar(np.arange(3) + (i - 1.5) * wdt, v, wdt, color=COL[m], label=NAMES[m])
    ax.set_xticks(range(3)); ax.set_xticklabels(["Ordinary", "Holiday\nwindow", "Storm\n(3 days)"], fontsize=7.5)
    ax.set_ylabel("MAPE (%)"); ax.set_title("Where the forecasts fail"); ax.legend(fontsize=5.8, frameon=False, loc="upper left")
    fig.tight_layout(); return fig

def fig_forecast(y: pd.Series, f: dict, hist_days=45):
    style(); fig, ax = plt.subplots(figsize=(7.2, 2.7)); end = y.index[-1]
    h = y[end - pd.Timedelta(days=hist_days): end] / 1e6; ax.plot(h.index, h.values, color="k", lw=1.1, label="Actual (to 5 Nov 2026)")
    d = f["snaive364g"]; ax.fill_between(d.index, d.lo / 1e6, d.hi / 1e6, color=COL["snaive364g"], alpha=.18, lw=0, label="80% interval")
    ax.plot(d.index, d.fc / 1e6, color=COL["snaive364g"], lw=1.6, label="Growth-adjusted seasonal naive (recommended)")
    ax.plot(f["gbm"].index, f["gbm"].fc / 1e6, color=COL["gbm"], lw=1.2, label="Gradient boosting")
    ax.plot(f["snaive364"].index, f["snaive364"].fc / 1e6, color=COL["snaive364"], lw=1, ls="--", label="Seasonal naive (364 d)")
    th = tf._holiday_dates(2026)["thanksgiving"]; ax.axvline(th, color="#d62728", lw=.8, ls=":"); ax.text(th, ax.get_ylim()[1] * .985, " Thanksgiving", fontsize=7, color="#d62728", va="top")
    import matplotlib.dates as mdates
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b")); ax.xaxis.set_major_locator(mdates.WeekdayLocator(byweekday=0, interval=2))
    ax.set_ylabel("Passengers (millions/day)"); ax.legend(fontsize=6.8, ncol=2, frameon=False, loc="lower left"); ax.set_title("30-day-ahead forecast from 5 Nov 2026 (6 Nov to 5 Dec 2026)")
    fig.tight_layout(); return fig
Displaying analysis.py.
