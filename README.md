# Day-Ahead Electricity Price Forecasting — European Bidding Zones

D+1 hourly forecast of SDAC day-ahead prices for **FR, DE-LU, BE, NL**, built only on information available before gate closure. The pipeline covers:

- data-quality controls and leakage-safe features, including gas and carbon prices;
- naive baselines, regularised linear models and LightGBM, per zone or global;
- monthly rolling re-training and rolling conformal prediction intervals;
- economic-consistency tests and SHAP;
- a local interactive dashboard.

> **Data sources**
> - [Energy-Charts API](https://api.energy-charts.info) (Fraunhofer ISE), licence **CC BY 4.0**: SDAC prices per bidding zone and the day-ahead load / solar / wind forecasts published by TSOs.
> - Yahoo Finance public chart API, **personal use only**: daily closes of the front-month Dutch TTF future (`TTF=F`) and of a physically backed EUA ETC (`CO2.L`, a proxy for the EUA price).
>
> Downloaded data stays in `data/` and is never committed.

## Pipeline

```
configs/step1.yaml ─► incremental ingestion ─► quality ─► hourly grid ─► features + fuels ─► leakage checks
   ─► chronological split + walk-forward CV ─► baselines / Ridge / Elastic Net / LightGBM (zone & global)
   ─► monthly rolling re-training ─► metrics by segment ─► static & rolling-conformal P10/P50/P90
   ─► economic tests + SHAP ─► Parquet outputs ─► Streamlit dashboard
```

| Package (`src/dayahead/`) | Role |
| --- | --- |
| `ingestion/` | Energy-Charts client (rate-limit aware), Yahoo fuel closes, **incremental raw store**: one Parquet file per series plus the coverage already downloaded |
| `quality/` | Per-zone quality table: duplicates, gaps, robust extremes, negative prices, 60→15 min break, 23/25-hour days |
| `preparation/` | Local time and DST, national holidays, complete UTC hourly grid, deduplication, quality flags (target never imputed) |
| `features/` | Calendar, price lags and rolling statistics, neighbour prices, fundamentals, **fuels** (TTF, EUA, CCGT short-run marginal cost, 7-day changes), **feature registry** |
| `features/leakage.py` | Availability of each source vs forecast creation time, perturbation test on day-D prices, correlation screen |
| `modeling/` | Chronological split, expanding-window CV, model specs from config, static fit, **monthly rolling re-training** |
| `evaluation/` | Segmented metrics, **rolling conformal intervals**, economic shock tests (load, wind, gas), **SHAP** (LightGBM TreeSHAP) |
| `pipeline.py` | End-to-end orchestration and CLI |
| `app/dashboard.py` | Local Streamlit + Plotly dashboard |

## Key modelling choices

- **Forecast creation time**: D-1 11:00 Europe/Brussels, before the 12:00 CET gate closure. Every feature declares its source and latest source day in a registry. Any feature published after that time is excluded automatically.
- **Fuels as of D-2**: the last available close is that of a trading day ≤ D-2. From it we derive:
  - the CCGT short-run marginal cost, `SRMC = TTF / 0.5 + 0.37 × EUA` ;
  - 7-day changes of each fuel price ;
  - an interaction with the residual-load share.
- **Delta target**: some models predict `price − mean price of the last 7 days`. This is essential for LightGBM, which cannot extrapolate beyond the price levels seen in training.
- **Per-zone vs global**: LightGBM is trained either per zone or once for all zones, with the zone as a categorical feature.
- **Rolling re-training**: at the start of every month of validation and test, each model is re-fitted on all prior data, with the hyperparameters selected on train. Only data available at that date is used.
- **Rolling conformal intervals**: P10/P50/P90 come from the quantiles of out-of-sample residuals over the previous 28 days. The static intervals, calibrated once on validation, are kept for comparison.
- **Selection on validation only**: hyperparameters are tuned by walk-forward CV inside train, and the model is chosen on validation MAE. The test set is never used for choices.

## Results (run of 28/11/2026, 4 zones, 01/2023 → 11/2026)

Split: train 2023-01-29 → 2025-10-03, validation 2025-10-04 → 2026-05-01, test 2026-05-02 → 2026-11-27. 64/64 features pass the leakage checks. During the test period, gas prices roughly double and day-ahead prices follow.

| Model | MAE val | MAE test | Bias test | P10–P90 coverage test (rolling conformal / static) |
| --- | --- | --- | --- | --- |
| **LightGBM global, rolling** (selected on val) | **14.2** | 26.6 | **−3.5** | 74% / 54% |
| LightGBM per zone | 14.4 | 33.9 | −21.4 | 75% / 42% |
| LightGBM global | 14.5 | 29.9 | −11.4 | 75% / 48% |
| Ridge, rolling | 15.6 | **24.3** | −9.8 | 78% / 60% |
| Elastic Net | 15.6 | 29.3 | −17.8 | 77% / 50% |
| Ridge | 15.7 | 28.0 | −16.8 | 77% / 51% |
| Persistence D-1 | 25.0 | 34.2 | −1.5 | 78% / 70% |

MAE and bias in €/MWh, all zones.

**Reading**

- **Fuels** improve every model. Before fuels were added, the best validation MAE was 16.0 and the best test MAE 30.1.
- **Monthly re-training** is the largest gain under a regime change. On the test set, LightGBM global goes from 29.9 to 26.6 and Ridge from 28.0 to 24.3. The bias of the selected model drops from about −24 to −3.5 €/MWh.
- **Global LightGBM** beats per-zone models on test (29.9 vs 33.9). It pools four times more data across correlated zones.
- **Rolling conformal intervals** raise test coverage from about 50% to 74–78%, against an 80% target. The intervals widen when volatility rises.
- **Economic tests**: 214 PASS, 4 WARN, 4 FAIL. All non-PASS results come from the historical-mean baseline, which never predicts negative prices. For every model, higher forecast load raises the price, more wind lowers it, and a gas shock raises it. LightGBM responds to a gas shock only weakly (+0.4 to +2.3 €/MWh for +10 €/MWh of TTF): the gas price level enters mostly through the 7-day price anchor.
- **Remaining issue**: the last test months (Oct–Nov 2026) stay difficult, with very high and volatile prices. The best test model (Ridge rolling) is not the one selected on validation, so model selection is not yet robust to regime changes.

## Getting started

```bash
python -m venv .venv && .venv\Scripts\activate        # macOS/Linux: source .venv/bin/activate
pip install -e ".[dev]"                               # add ",tracking" for MLflow (optional)
pytest                                                # 21 offline tests on synthetic data

cd src
python -m dayahead.pipeline                           # full run (first download ≈ 20 min, then incremental)
python -m dayahead.pipeline --areas FR --start 2025-06-01 --no-rolling   # quick run
cd ..
streamlit run app/dashboard.py                        # local dashboard on the latest run
```

The dashboard has seven tabs:
1. **Synthèse**: KPIs and model comparison.
2. **Réel vs prévu**: actual vs predicted prices, with the P10–P90 band.
3. **Erreurs et biais**: monthly bias drift, error by hour and by price level.
4. **Intervalles**: coverage, static vs conformal, over time.
5. **Explicabilité**: SHAP importance, SHAP beeswarm, linear coefficients.
6. **Fondamentaux et cohérence**: price vs CCGT marginal cost, price vs residual load, economic tests.
7. **Qualité**: data-quality and leakage reports.

The notebook `notebooks/01_day_ahead_forecasting.ipynb` walks through each step by calling the package functions.

Outputs are written to `outputs/<run_id>/` (latest run id in `outputs/LATEST`):
- predictions with P10/P50/P90;
- long-format metrics;
- reports (quality, leakage, coverage, SHAP, economic tests, CV results);
- figures.

## Next steps

- Coal and power futures (front-month) as additional level anchors. Weather forecasts with their issue time. Nuclear availability (FR). Cross-border capacities.
- Model selection robust to regime changes: pick on rolling-window performance, or ensemble the rolling models.
- Quantile models (LightGBM quantile loss) compared with conformal intervals.
- Neural models (MLP, then LSTM/GRU) with MAE or Huber loss.
- Native 15-minute modelling. Automated daily report.
