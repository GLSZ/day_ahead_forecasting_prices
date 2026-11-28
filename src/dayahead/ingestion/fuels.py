"""Prix des combustibles (clôtures quotidiennes) : TTF (gaz) et EUA (CO2), via l'API publique de graphiques Yahoo Finance.

Usage personnel uniquement : ces données ne sont pas redistribuables (le cache data/ n'est pas publié).
Date de cotation = date dans le fuseau de la place de cotation. La clôture du jour t est supposée publiée
le soir de t (règle `fuel` de la configuration) : pour une livraison en D, la feature utilise la dernière
clôture d'un jour de cotation <= D - lag_days (2 par défaut, car la prévision est produite en D-1 à 11:00).
"""
from __future__ import annotations

import logging
import time

import pandas as pd
import requests

log = logging.getLogger(__name__)

CHART_URL = "https://query1.finance.yahoo.com/v8/finance/chart/{ticker}"
HEADERS = {"User-Agent": "Mozilla/5.0"}


def fetch_daily_closes(ticker: str, start: str, end: str, session: requests.Session | None = None,
                       retries: int = 4) -> pd.DataFrame:
    """Clôtures quotidiennes [start, end] -> DataFrame(trade_date naïve, close)."""
    s = session or requests.Session()
    p1 = int(pd.Timestamp(start, tz="UTC").timestamp())
    p2 = int((pd.Timestamp(end, tz="UTC") + pd.Timedelta(days=1)).timestamp())
    for attempt in range(retries):
        r = s.get(CHART_URL.format(ticker=ticker), params={"period1": p1, "period2": p2, "interval": "1d"},
                  headers=HEADERS, timeout=60)
        if r.status_code == 200:
            break
        time.sleep(3 * 2 ** attempt)
    else:
        raise RuntimeError(f"Yahoo {ticker} : HTTP {r.status_code}")
    res = (r.json().get("chart", {}).get("result") or [None])[0]
    if not res or not res.get("timestamp"):
        return pd.DataFrame({"trade_date": pd.Series(dtype="datetime64[ns]"), "close": pd.Series(dtype="float64")})
    tz = res["meta"].get("exchangeTimezoneName", "UTC")
    dates = pd.to_datetime(res["timestamp"], unit="s", utc=True).tz_convert(tz).tz_localize(None).normalize()
    close = res["indicators"]["quote"][0]["close"]
    df = pd.DataFrame({"trade_date": dates.astype("datetime64[ns]"), "close": pd.to_numeric(pd.Series(close), errors="coerce")})
    return df.dropna().drop_duplicates("trade_date", keep="last")


def fuel_daily_table(series: dict[str, pd.DataFrame], efficiency: float, emission: float) -> pd.DataFrame:
    """Table quotidienne (jours de cotation) : ttf, eua, coût marginal court terme d'un CCGT et variations."""
    frames = [df.set_index("trade_date")["close"].rename(f"{name}_close") for name, df in series.items() if df is not None and len(df)]
    if not frames:
        return pd.DataFrame(columns=["trade_date"])
    t = pd.concat(frames, axis=1).sort_index().ffill()
    t.index.name = "trade_date"
    if {"ttf_close", "eua_close"} <= set(t.columns):
        # SRMC CCGT (EUR/MWh élec) = gaz / rendement + CO2 x facteur d'émission
        t["srmc_ccgt_close"] = t["ttf_close"] / efficiency + emission * t["eua_close"]
    return t.reset_index()


def asof_fuel_features(delivery_dates: pd.Series, fuel_daily: pd.DataFrame, lag_days: int) -> pd.DataFrame:
    """Pour chaque date de livraison D : dernière clôture d'un jour <= D - lag_days, et variation sur 7 jours
    (clôture <= D - lag_days - 7). Renvoie une table indexée par la date de livraison."""
    if fuel_daily.empty:
        return pd.DataFrame(index=pd.DatetimeIndex(delivery_dates.unique(), name="delivery_date_local"))
    d = pd.DataFrame({"delivery_date_local": pd.DatetimeIndex(delivery_dates.unique()).sort_values()})
    cols = [c for c in fuel_daily.columns if c.endswith("_close")]
    f = fuel_daily.sort_values("trade_date")
    out = d.copy()
    for shift, suffix in [(lag_days, ""), (lag_days + 7, "_7d_before")]:
        key = d.assign(_k=d.delivery_date_local - pd.Timedelta(days=shift)).sort_values("_k")
        m = pd.merge_asof(key, f[["trade_date"] + cols], left_on="_k", right_on="trade_date", direction="backward")
        m = m.set_index("delivery_date_local")[cols + ["trade_date"]].reindex(out.delivery_date_local)
        for c in cols:
            out[c.replace("_close", "") + suffix] = m[c].to_numpy()
        if suffix == "":
            out["fuel_trade_date"] = m["trade_date"].to_numpy()
    return out.set_index("delivery_date_local")
