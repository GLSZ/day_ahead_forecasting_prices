# Day-Ahead Electricity Price Forecasting — European Bidding Zones

D+1 hourly forecast of SDAC day-ahead prices for **FR, DE-LU, BE, NL**, built only on information available before gate closure. This repository contains **step 1**: data-quality controls, leakage-safe feature engineering, naive baselines and regularised linear models, segmented evaluation, empirical prediction intervals and economic-consistency tests.

> **Data source**: public [Energy-Charts API](https://api.energy-charts.info) (Fraunhofer ISE), licence **CC BY 4.0**. It provides SDAC prices per bidding zone and the day-ahead load / solar / wind forecasts published by TSOs. No proprietary data is used.

## Pipeline

```
configs/step1.yaml ─► ingestion ─► quality ─► preparation ─► features ─► leakage checks
                     (API+cache)  (per zone)  (hourly grid)  (registry)   (a)(b)(c)
        ─► chronological split + walk-forward CV ─► baselines / Ridge / Elastic Net / Ridge-delta
        ─► metrics by segment ─► P10/P50/P90 ─► economic tests ─► figures ─► Parquet / Delta / MLflow
```

| Package (`src/dayahead/`) | Role |
| --- | --- |
| `config.py` | Loads and validates the YAML config (zones, dates, horizon, availability rules, grids) |
| `ingestion/` | Energy-Charts client (retry, chunking), local Parquet cache, raw-schema validation |
| `quality/` | Per-zone quality table: duplicates, gaps, extremes (robust z-score), negative prices, 60→15 min break, 23/25-hour days |
| `preparation/` | Local time and DST, national holidays, complete UTC hourly grid, deduplication, quality flags (target never imputed) |
| `features/` | Calendar (cyclic encoding), price lags D-1/D-2/D-7, rolling stats, neighbour prices, fundamentals, **feature registry** |
| `features/leakage.py` | (a) availability of each source vs forecast creation time, (b) perturbation test on day-D prices, (c) correlation screen |
| `modeling/` | Chronological train/val/test split, expanding-window CV, per-zone Ridge / Elastic Net / Ridge-delta pipelines |
| `evaluation/` | MAE, RMSE, MedAE, bias, WAPE, sMAPE, R², P90 error, sign accuracy, negative / high-price recall; intervals; economic tests |
| `reporting/`, `tracking/` | Figures, Parquet outputs (Delta on Databricks if configured), optional MLflow logging |
| `pipeline.py` | End-to-end orchestration and CLI |

## Key modelling choices

- **Forecast creation time**: D-1 11:00 Europe/Brussels, before the 12:00 CET gate closure. Every feature carries its latest source day `D-k` in a registry. A feature is **automatically excluded** if its source is published after that time.
- **No leakage by construction**: price windows stop at D-1. Imputation and scaling are fitted on train only. Hyperparameters are chosen by walk-forward CV inside train, and the model is selected on validation. Test is never used for choices.
- **Hourly modelling**: since 1 Oct 2025, quarter-hour prices are averaged to hourly values and the native step is kept. DST days (23 h / 25 h) are handled in local time.
- **Ridge-delta**: the target is `price − mean price of the last 7 days`. This variant reduces sensitivity to price-level shifts.

## Results (run of 28/11/2026, 4 zones, 01/2023 → 11/2026)

Split: train 2023-01-29 → 2025-10-03, validation 2025-10-04 → 2026-05-01, test 2026-05-02 → 2026-11-27. 57/57 features pass the leakage checks.

| Model | MAE val (€/MWh) | MAE test (€/MWh) | Bias test |
| --- | --- | --- | --- |
| Elastic Net (selected on val) | **16.0** | 34.0 | −23.5 |
| Ridge | 16.3 | 31.7 | −21.6 |
| Ridge-delta | 16.3 | **30.1** | −18.0 |
| Persistence D-1 | 25.0 | 34.2 | −1.5 |
| Persistence D-7 | 32.7 | 49.5 | −6.8 |
| Historical mean (zone, weekday, hour) | 31.2 | 69.4 | −51.8 |

**Reading.** Linear models beat persistence by about 35% on validation. The gap mostly disappears on the test period, where prices rise sharply. Without fuel prices (gas, CO₂), the models under-forecast systematically: bias of −18 to −24 €/MWh. Validation-calibrated P10–P90 intervals cover only about 50% of test hours, against an 80% target. Economic tests: 113 PASS, 4 WARN, 4 FAIL. All non-PASS results come from the historical-mean baseline, which never predicts negative prices. For the linear models, higher forecast load raises the price and higher wind lowers it.

## Getting started

```bash
python -m venv .venv && .venv\Scripts\activate        # macOS/Linux: source .venv/bin/activate
pip install -e ".[dev]"                               # add ",tracking" for MLflow
pytest                                                # 15 offline tests on synthetic data

cd src
python -m dayahead.pipeline                           # full run (first download ≈ 20 min, then cached)
python -m dayahead.pipeline --areas FR --start 2025-06-01 --no-plots   # quick run
```

Notebook: `notebooks/01_step1_baselines_linear.ipynb` walks through each step by calling the package functions. On **Databricks**, clone the repository as a Git folder and run the notebook. Set `mlflow.experiment` to an absolute workspace path, and set `delta_output.catalog` / `delta_output.schema` to write Delta tables.

Outputs: `outputs/<run_id>/` contains clean data, features, predictions (P10/P50/P90), long-format metrics, reports and figures.

## Limitations and next steps

- Add **fuel and carbon prices** (TTF day-ahead, EUA) with their publication times, the main driver of the test-period bias.
- **Rolling re-training** and adaptive (conformal) intervals to cope with regime changes.
- Gradient boosting (LightGBM), per-zone vs global models, SHAP. Then neural models (MLP, LSTM/GRU) and quantile losses.
- Weather forecasts with a proper vintage (issue time), nuclear availability (FR), cross-border capacities.
- Native 15-minute modelling. Faster incremental ingestion. Monitoring dashboard and automated report.
