"""Données synthétiques au format de l'ingestion (aucun appel réseau) et configuration de test."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from dayahead.config import load_config
from dayahead.ingestion.fuels import fuel_daily_table
from dayahead.ingestion.loader import RawInputs

START, END = "2025-01-01", "2025-06-30"     # inclut le passage à l'heure d'été (30/03/2025)
AREAS = ["FR", "BE"]


def make_fuels(seed: int = 1) -> dict[str, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    days = pd.bdate_range("2024-11-01", END)
    ttf = 40 + np.cumsum(rng.normal(0, 0.8, len(days)))
    eua = 70 + np.cumsum(rng.normal(0, 0.5, len(days)))
    return {"ttf": pd.DataFrame({"trade_date": days, "close": ttf}), "eua": pd.DataFrame({"trade_date": days, "close": eua})}


def make_raw(seed: int = 0) -> RawInputs:
    rng = np.random.default_rng(seed)
    fuels_series = make_fuels()
    fuels = fuel_daily_table(fuels_series, 0.5, 0.37)
    srmc = fuels.set_index("trade_date")["srmc_ccgt_close"]
    price_frames, fc_frames = [], []
    for i, area in enumerate(AREAS):
        ts = pd.date_range(pd.Timestamp(START, tz="Europe/Paris").tz_convert("UTC"),
                           pd.Timestamp(pd.Timestamp(END) + pd.Timedelta(days=1), tz="Europe/Paris").tz_convert("UTC"),
                           freq="h", inclusive="left")
        local = ts.tz_convert("Europe/Paris")
        h = local.hour.to_numpy()
        load = 50_000 + 8_000 * np.sin(2 * np.pi * (h - 7) / 24) + rng.normal(0, 1_000, len(ts))
        solar = np.clip(9_000 * np.sin(np.pi * (h - 6) / 14), 0, None) * rng.uniform(0.3, 1, len(ts))
        wind = 6_000 + 3_000 * np.sin(np.arange(len(ts)) / 40) + rng.normal(0, 500, len(ts))
        gas = srmc.reindex(pd.DatetimeIndex(local.tz_localize(None).normalize()), method="ffill").to_numpy()
        price = 0.8 * gas - 60 + 0.004 * (load - solar - wind) + rng.normal(0, 8, len(ts)) + 5 * i
        p = pd.DataFrame({"market_area": area, "delivery_datetime_utc": ts, "day_ahead_price_eur_mwh": price})
        p = pd.concat([p, p.iloc[[100]]], ignore_index=True)          # un doublon
        p.loc[p.index[200:224], "day_ahead_price_eur_mwh"] = np.nan    # une journée sans prix
        price_frames.append(p)
        for var, val in [("load", load), ("solar", solar), ("wind_onshore", wind * 0.8), ("wind_offshore", wind * 0.2)]:
            fc_frames.append(pd.DataFrame({"market_area": area, "delivery_datetime_utc": ts, "variable": var, "value": val}))
    return RawInputs(pd.concat(price_frames, ignore_index=True), pd.concat(fc_frames, ignore_index=True), fuels, fuels_series)


@pytest.fixture(scope="session")
def inputs():
    return make_raw()


@pytest.fixture(scope="session")
def raw(inputs):
    return inputs.price, inputs.forecasts


@pytest.fixture(scope="session")
def config(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("run")
    return load_config(start_date=START, end_date=END, areas=AREAS, cv_n_folds=2,
                       ridge_alphas=[1.0, 100.0], enet_grid={"alpha": [0.3], "l1_ratio": [0.5]},
                       lgbm_grid=[{"num_leaves": 15, "learning_rate": 0.1, "n_estimators": 60, "min_child_samples": 20}],
                       rolling={"enabled": True, "window_months": None, "models": ["ridge", "lgbm_global"]},
                       conformal={"window_days": 14, "min_obs": 48}, shap_sample=300,
                       paths={"cache_dir": str(tmp / "cache"), "output_dir": str(tmp / "out")},
                       ingestion={"store_dir": str(tmp / "raw")}, mlflow={"enabled": False})
