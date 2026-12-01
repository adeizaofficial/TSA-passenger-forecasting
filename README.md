# Forecasting daily US air-passenger volume 30 days ahead

NUTDTS816 Time Series Analysis, Group B (Fregene Ofe Favour, Oricha Adeiza Philip). Lecturer: Dr Tolulope Adesina.

We forecast the national number of passengers screened at US TSA checkpoints for each of the next 30 days, and test on rolling
out-of-sample forecasts (101 origins, 1 Jan 2024 to 27 Sep 2026, horizons 1 to 30 days) whether a machine-learning or a classical
model beats the 364-day seasonal-naive benchmark.

**Run it:** open `notebooks/TSA_forecasting_Group_B.ipynb` in Google Colab (REPO_URL: "https://github.com/adeizaofficial/tsa-passenger-forecasting")
and choose *Runtime > Restart session and run all*. It installs nothing and takes about 2 to 5 minutes.
Colab link: `https://colab.research.google.com/github/adeizaofficial/tsa-passenger-forecasting/blob/main/notebooks/TSA_forecasting_Group_B.ipynb`

## Main result (all 30 horizons pooled)

| Model | MAE (passengers/day) | MAPE | MASE | MAE vs benchmark | 80% coverage |
|---|---|---|---|---|---|
| Seasonal naive (364 d), **benchmark** | 111,888 | 4.59% | 0.875 | 0% | 71.0% |
| Seasonal naive (7 d) | 191,198 | 8.15% | 1.495 | +70.9% | 79.4% |
| Growth-adjusted seasonal naive | **91,057** | **3.84%** | **0.712** | **-18.6%** | 81.0% |
| Regression + AR errors (classical) | 130,157 | 5.56% | 1.018 | +16.3% | 79.1% |
| Gradient boosting (ML) | 95,688 | 4.07% | 0.748 | -14.5% | 71.7% (76.2% recalibrated) |

Gradient boosting beats the required benchmark, but a growth-adjusted seasonal naive (last year's value times recent year-on-year growth)
does at least as well; their difference is not statistically distinguishable from zero. The classical regression does not beat the benchmark.
MASE is scaled by the 2023 in-sample MAE of the 7-day seasonal naive.

## Layout

```
data/        raw TSA file as supplied + provenance (data/README.md)
src/         tsa_forecast.py (models, rolling-origin backtest), analysis.py (metrics, tests, figures)
notebooks/   TSA_forecasting_Group_B.ipynb  (runs top to bottom; stored outputs are from one clean run)
results/     backtest_long.csv (every forecast, 18,180 rows per run) and the summary tables
figures/     figures used in the report
```

## Reproduce locally

```
pip install -r requirements.txt
jupyter nbconvert --to notebook --execute notebooks/TSA_forecasting_Group_B.ipynb
```

Only numpy, pandas, scikit-learn, matplotlib, scipy and python-dateutil are used; versions are pinned in `requirements.txt` (the versions used for the results).
Random seeds are fixed (`random_state=0`, bootstrap seed 0). Results can differ in the last digits across library versions.

## Limitations

National daily totals only (not by airport); weather and operational shocks (for example the January 2026 winter storm) are not forecastable
by any model here; 14 of the 21 holiday dates in 2024 to 2026 are misaligned with the 364-day benchmark, which affects both the benchmark and its intervals.
The gradient-boosting model is scikit-learn's `HistGradientBoostingRegressor`, a histogram gradient-boosting method in the LightGBM family; LightGBM itself was not used.

## Licence

Code: MIT (see `LICENSE`). Data: published by the U.S. TSA, see `data/README.md`.
