import numpy as np
import pandas as pd
import pytest

from dayahead.ingestion.fuels import asof_fuel_features, fuel_daily_table
from dayahead.ingestion.store import RawStore


def _fetch_log(calls):
    def fetch(a, b):
        calls.append((a, b))
        days = pd.date_range(a, b, freq="D")
        return pd.DataFrame({"trade_date": days, "close": np.arange(len(days), dtype=float)})
    return fetch


def test_store_is_incremental(tmp_path):
    store, calls = RawStore(tmp_path), []
    df = store.update("x", _fetch_log(calls), "2025-01-01", "2025-01-31", ["trade_date"], refresh_last_days=3)
    assert calls == [("2025-01-01", "2025-01-31")] and len(df) == 31
    calls.clear()
    df = RawStore(tmp_path).update("x", _fetch_log(calls), "2025-01-01", "2025-02-10", ["trade_date"], refresh_last_days=3)
    assert calls == [("2025-01-29", "2025-02-10")]          # seuls les derniers jours + la nouvelle période
    assert len(df) == 41 and not df.trade_date.duplicated().any()
    calls.clear()
    RawStore(tmp_path).update("x", _fetch_log(calls), "2024-12-25", "2025-02-10", ["trade_date"], refresh_last_days=0)
    assert calls == [("2024-12-25", "2024-12-31")]          # extension vers le passé uniquement


def test_store_remembers_empty_series(tmp_path):
    store, calls = RawStore(tmp_path), []
    empty = lambda a, b: calls.append((a, b)) or pd.DataFrame()
    store.update("absent", empty, "2025-01-01", "2025-03-31", ["trade_date"], refresh_last_days=0)
    RawStore(tmp_path).update("absent", empty, "2025-01-01", "2025-03-31", ["trade_date"], refresh_last_days=0)
    assert len(calls) == 1                                  # pas de nouvelle requête pour une série vide déjà couverte


def test_fuel_asof_respects_lag():
    days = pd.bdate_range("2025-03-03", "2025-03-21")       # lundis -> vendredis
    series = {"ttf": pd.DataFrame({"trade_date": days, "close": np.arange(len(days), dtype=float)}),
              "eua": pd.DataFrame({"trade_date": days, "close": np.full(len(days), 70.0)})}
    daily = fuel_daily_table(series, 0.5, 0.37)
    assert daily.srmc_ccgt_close.iloc[0] == pytest.approx(0 / 0.5 + 0.37 * 70)
    f = asof_fuel_features(pd.Series(pd.to_datetime(["2025-03-19", "2025-03-17"])), daily, lag_days=2)
    # livraison mer. 19/03 -> clôture du lun. 17/03 ; livraison lun. 17/03 -> clôture du ven. 14/03 (pas de week-end)
    assert f.loc["2025-03-19", "fuel_trade_date"] == pd.Timestamp("2025-03-17")
    assert f.loc["2025-03-17", "fuel_trade_date"] == pd.Timestamp("2025-03-14")
    assert f.loc["2025-03-19", "ttf"] - f.loc["2025-03-19", "ttf_7d_before"] == pytest.approx(5)
