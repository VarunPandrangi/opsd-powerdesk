# OPSD PowerDesk

[Workflow overview](#workflow-overview) · [Quick check](#quick-check)

A day-ahead electricity-demand forecasting and anomaly-detection project for Germany, France, and Spain. It compares SARIMA and GRU models over a 24-hour horizon using hourly Open Power System Data.

[Read the project report](time_series_report.pdf) · [Explore the full metrics CSV](outputs/metrics_summary.csv)

![OPSD PowerDesk showing grid forecast replay](docs/screenshots/readme-preview.jpg)

[PowerDesk 3D replay showing measured load and forecast errors over time](docs/screenshots/load-in-depth.jpg)

[Forecast replay and alert review](docs/screenshots/fresh-powerdesk-replay.jpg) lets you switch the plotted history window and inspect the latest flagged hours within that window.

The **3D Load and Error** tab plots the last 96 paired observations against the zero-error forecast plane. Drag the chart or use the arrow keys to rotate it.

## Run the dashboard

The dashboard replays saved outputs from the repository. A raw-data download and model training are optional for this workflow.

```bash
python -m pip install -r requirements-dashboard.txt
python -m streamlit run src/dashboard_app.py
```

Open `http://localhost:8501`, choose a country, and move the timeline to inspect historic forecasts, intervals, and flagged anomalies. Germany includes an online adaptation replay. France and Spain show the saved test-set forecasts and residual flags.

![Select a grid, replay time, and history window.](docs/screenshots/fresh-powerdesk-replay.jpg)

## Day-ahead benchmark

![Compare the French grid forecast with measured demand and the prior week.](docs/screenshots/day-ahead.jpg)

Choose **Day-ahead benchmark**. Select a date to compare the recorded load, a weekly baseline and a gradient-boosted forecast. Download the paired hours as CSV. Regenerate the [report](outputs/day_ahead.json) with `python -m src.day_ahead` after you install `requirements.txt`.

| Grid | Test hours | Last week MAE (MW) | Direct model MAE (MW) | Blend MAE (MW) | Band coverage |
| --- | ---: | ---: | ---: | ---: | ---: |
| Germany | 5,040 | 2,142.63 | 1,542.49 | **1,479.48** | 86.69% |
| Spain | 5,060 | 1,163.90 | 788.39 | **775.38** | 85.10% |
| France | 5,048 | 2,377.54 | 1,558.51 | **1,476.71** | 92.75% |

The first model predicts demand directly. The second predicts the change from the same hour last week. It uses recent daily ranges and changes in the prior week's hourly load. Every measurement is at least 24 hours old at the target hour.

1. Fit both models on the first 70% of the timeline.
2. Use the next 10% to choose the weight that minimizes mean absolute error (MAE). Test weights from 0 to 100% in steps of 25%. Germany gave the second model 50% weight. Spain and France gave it 25%.
3. Refit on the first 80%. Use the next 10% to estimate a 90% error band for each hour of the day.
4. Score the final 10%. Start each split at midnight UTC. Skip missing targets and missing weekly lags for all methods.

The blend reduced MAE on all three historical replays. Coverage fell short of 90% in Germany and Spain. Treat the band as an estimate. These dates were also used for earlier benchmarks. Check a new period before deployment.

## Saved test results

The table reports sMAPE on the held-out split from the [saved benchmark](outputs/metrics_summary.csv). Lower is better.

| Grid | SARIMA sMAPE | GRU sMAPE |
| --- | ---: | ---: |
| Germany | 5.19% | 4.65% |
| France | 4.84% | 3.97% |
| Spain | 4.52% | 4.63% |

## Reproduce the pipeline

Use Python 3.11 or 3.12 from the repository root. Download the hourly single-index CSV from [Open Power System Data](https://data.open-power-system-data.org/time_series/2020-10-06/) and save it to `data/time_series_60min_singleindex.csv` or update the source path in [config.yaml](config.yaml). Input columns include `utc_timestamp` and the actual ENTSO-E load for each configured country.

```bash
python -m pip install -r requirements.txt
python run_pipeline.py
```

The pipeline cleans the data, fits and evaluates both forecasters, applies rolling z-score and CUSUM checks to residuals, trains the secondary anomaly classifier, then runs an online adaptation simulation. Regenerating forecasts can take substantially longer than launching the dashboard and updates files in `outputs/`.

The SARIMAX and GRU backtests score the last forecast window even if it contains fewer than 24 hours. For the GRU, supply at least 192 consecutive training hours. The first evaluation hour must follow the last training hour. Run `python -m unittest test_gru` with the training dependencies to check these boundaries. MAPE is undefined when all actual values are zero. MASE is undefined when the training series cannot provide a seasonal scale.

## Review anomaly alerts

```mermaid
flowchart LR
  A["Hourly electricity demand"] --> B["Chronological forecast backtests"]
  B --> C["Residuals and forecast intervals"]
  C --> D["Rule-derived flags"]
  D --> E["Dashboard replay"]
  C --> F["Chronological classifier evaluation"]
```

The replay gives an analyst a place to inspect a flagged hour alongside observed load, forecast, interval and the surrounding timeline. The saved forecasts describe historical experiments. In particular, the recorded SARIMA backtest uses observed generation inputs where those columns are available.

Run `python src/anomaly_ml.py` with the scientific requirements installed to evaluate the secondary classifier on the checked-in residuals. Its thresholds are selected on a chronological validation slice before scoring a later test slice. Labels come from residual and interval rules. In the [reported holdout](outputs/anomaly_ml_eval.json), average precision was **0.475** against a **3.8%** positive rate on 2,219 examples.

![Inspect the observed load outside the forecast interval.](outputs/plots/DE_anomaly_example.png)

![Review measured load and forecast error in three dimensions.](docs/screenshots/load-in-depth.jpg)

## Workflow overview

![Forecast replay workflow](docs/workflow.svg)

1. Select a grid.
2. Set the replay time.
3. Compare load values.
4. Review flagged hours.

## Quick check

1. Open Forecast Replay.
2. Select France.
3. Set the history window.
4. Expand the flagged hours.
5. Compare the actual load and forecast for one row.

**Expected result.** The chart uses the selected history window. The alert table shows actual load, forecast load, and error.

**If the check fails.** Use a longer history window if the table has no flagged hours. Check the replay timestamp because the sample grid uses historical data.
