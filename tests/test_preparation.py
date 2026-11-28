import datetime as dt

import numpy as np
import pandas as pd

from dayahead.preparation.calendar import add_local_time, day_length_hours, easter_sunday, national_holidays
from dayahead.preparation.clean import post_clean_checks, prepare_hourly
from dayahead.quality.checks import price_quality_summary


def test_easter_and_holidays():
    assert easter_sunday(2024) == dt.date(2024, 3, 31)
    assert easter_sunday(2025) == dt.date(2025, 4, 20)
    assert national_holidays("FR", 2025)[dt.date(2025, 7, 14)] == "Fête nationale"
    assert dt.date(2025, 4, 18) in national_holidays("DE_LU", 2025)          # Vendredi saint


def test_day_length_dst():
    days = pd.to_datetime(["2025-03-30", "2025-06-01", "2025-10-26"])
    assert list(day_length_hours(days, "Europe/Paris")) == [23, 24, 25]


def test_local_time_iso_offset():
    df = pd.DataFrame({"market_area": ["FR", "FR"],
                       "delivery_datetime_utc": pd.to_datetime(["2025-01-15 10:00", "2025-07-15 10:00"], utc=True)})
    out = add_local_time(df, {"FR": {"tz": "Europe/Paris"}})
    assert list(out.delivery_datetime_local_iso) == ["2025-01-15T11:00:00+01:00", "2025-07-15T12:00:00+02:00"]


def test_prepare_hourly_grid_and_flags(raw, config):
    raw_price, raw_fc = raw
    clean = prepare_hourly(raw_price, raw_fc, config)
    chk = post_clean_checks(clean, config)            # lève une erreur si grille ou clé invalide
    assert (chk.n_hours == chk.n_expected_hours).all()
    assert clean.had_duplicates.sum() == len(config["market_areas"])
    assert clean.is_missing_target.sum() == 24 * len(config["market_areas"])   # cible jamais imputée
    dst = clean[(clean.market_area == "FR") & (clean.delivery_date_local == "2025-03-30")]
    assert len(dst) == 23 and (dst.day_length_h == 23).all()


def test_quarter_hour_aggregation(config):
    ts = pd.date_range("2025-01-02 00:00", periods=8, freq="15min", tz="UTC")
    raw_price = pd.DataFrame({"market_area": "FR", "delivery_datetime_utc": ts, config["target_col"]: np.arange(8.0)})
    raw_fc = pd.DataFrame(columns=["market_area", "delivery_datetime_utc", "variable", "value"])
    raw_fc["delivery_datetime_utc"] = pd.to_datetime(raw_fc["delivery_datetime_utc"], utc=True)
    cfg = {**config, "market_areas": {"FR": config["market_areas"]["FR"]}}
    clean = prepare_hourly(raw_price, raw_fc, cfg).set_index("delivery_datetime_utc")
    assert clean.loc[ts[0], config["target_col"]] == 1.5          # moyenne de 0,1,2,3
    assert clean.loc[ts[4], "source_time_step_min"] == 15


def test_quality_summary(raw, config):
    dq = price_quality_summary(raw[0], config).set_index("market_area")
    assert (dq.n_duplicates == 1).all()
    assert (dq.n_days_23h == 1).all() and (dq.n_days_25h == 0).all()
