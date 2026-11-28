import numpy as np
import pandas as pd
import pytest

from dayahead.config import load_config
from dayahead.features.build import build_features
from dayahead.features.leakage import check_feature_availability, perturbation_leakage_test
from dayahead.features.registry import build_feature_registry
from dayahead.preparation.calendar import holidays_table
from dayahead.preparation.clean import prepare_hourly

from .conftest import AREAS, END, START


@pytest.fixture(scope="module")
def built(raw, inputs, config):
    clean = prepare_hourly(*raw, config)
    hol = holidays_table(AREAS, START, END)
    return clean, hol, build_features(clean, hol, config, inputs.fuels)


def test_registry_complete(built):
    _, _, f = built
    missing = [c for c in build_feature_registry(AREAS) if c not in f]
    assert not missing


def test_price_lags_use_previous_days_only(built, config):
    _, _, f = built
    T = config["target_col"]
    fr = f[f.market_area == "FR"].set_index("delivery_datetime_local")
    t = pd.Timestamp("2025-05-20 14:00")
    assert fr.loc[t, "price_lag_d1"] == pytest.approx(fr.loc[t - pd.Timedelta(days=1), T])
    assert fr.loc[t, "price_lag_d7"] == pytest.approx(fr.loc[t - pd.Timedelta(days=7), T])
    prev_day = fr.loc["2025-05-19", T]
    assert fr.loc[t, "price_d1_mean"] == pytest.approx(prev_day.mean())
    assert fr.loc[t, "price_d1_std"] == pytest.approx(prev_day.std())
    last7 = fr.loc["2025-05-13":"2025-05-19", T]
    assert fr.loc[t, "price_7d_mean"] == pytest.approx(last7.mean())
    same_dow = fr[(fr.index.hour == 14) & (fr.index.dayofweek == t.dayofweek) & (fr.index < "2025-05-20")][T]
    assert fr.loc[t, "pred_hist_mean_dow_hour"] == pytest.approx(same_dow.mean())


def test_perturbation_no_leakage(built, inputs, config):
    clean, hol, _ = built
    cols = list(build_feature_registry(AREAS))
    changed, propagated = perturbation_leakage_test(clean, hol, config, "2025-04-15", cols, inputs.fuels)
    assert changed == {}
    assert propagated > 0


def test_availability_rules(built, config):
    _, _, f = built
    reg = build_feature_registry(AREAS)
    report = check_feature_availability(f, reg, config["availability_rules"])
    assert (report.decision == "OK").all()
    strict = load_config(start_date=START, end_date=END, areas=AREAS, strict_availability=True)
    report_s = check_feature_availability(f, reg, strict["availability_rules"]).set_index("feature")
    assert report_s.loc["solar_fc_mw", "decision"] == "EXCLUE"
    assert report_s.loc["load_fc_mw", "decision"] == "OK"


def test_availability_detects_leak(built, config):
    """Une feature qui lirait le prix du jour D (k=0) doit être exclue."""
    _, _, f = built
    f = f.assign(leaky_same_day_price=f[config["target_col"]])
    reg = {"leaky_same_day_price": {"family": "prix", "sources": [("price", 0)]}}
    report = check_feature_availability(f, reg, config["availability_rules"])
    assert report.decision.iloc[0] == "EXCLUE" and report.n_rows_violating.iloc[0] > 0


def test_fundamentals(built):
    _, _, f = built
    row = f.dropna(subset=["load_fc_mw"]).iloc[1000]
    assert row.wind_fc_mw == pytest.approx(row.wind_onshore_fc_mw + row.wind_offshore_fc_mw)
    assert row.residual_load_fc_mw == pytest.approx(row.load_fc_mw - row.wind_fc_mw - row.solar_fc_mw)
    assert np.isfinite(f["load_fc_mw_dev28d"].iloc[-1])


def test_fuel_features_present_and_lagged(built, inputs):
    _, _, f = built
    fr = f[f.market_area == "FR"].set_index("delivery_datetime_local")
    row = fr.loc[pd.Timestamp("2025-05-21 10:00")]                   # mercredi -> clôture du lundi 19/05
    daily = inputs.fuels.set_index("trade_date")
    assert row.ttf_eur_mwh == pytest.approx(daily.loc["2025-05-19", "ttf_close"])
    assert row.srmc_ccgt_eur_mwh == pytest.approx(daily.loc["2025-05-19", "srmc_ccgt_close"])
