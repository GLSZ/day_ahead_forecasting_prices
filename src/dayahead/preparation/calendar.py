"""Temps local, journées de 23/25 h et jours fériés nationaux (calcul interne, sans dépendance externe)."""
from __future__ import annotations

import datetime as dt

import numpy as np
import pandas as pd


def easter_sunday(year: int) -> dt.date:
    """Dimanche de Pâques (algorithme grégorien anonyme)."""
    a, b, c = year % 19, year // 100, year % 100
    d, e = b // 4, b % 4
    f = (b + 8) // 25
    g = (b - f + 1) // 3
    h = (19 * a + b - d - g + 15) % 30
    i, k = c // 4, c % 4
    l = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * l) // 451
    month = (h + l - 7 * m + 114) // 31
    day = ((h + l - 7 * m + 114) % 31) + 1
    return dt.date(year, month, day)


def national_holidays(area: str, year: int) -> dict[dt.date, str]:
    """Jours fériés nationaux (fédéraux pour DE_LU) d'une zone de marché pour une année."""
    E = easter_sunday(year)
    d = lambda mo, dd: dt.date(year, mo, dd)
    e = lambda k: E + dt.timedelta(days=k)
    hol = {d(1, 1): "Nouvel an", e(1): "Lundi de Pâques", e(39): "Ascension", e(50): "Lundi de Pentecôte", d(12, 25): "Noël"}
    if area == "FR":
        hol.update({d(5, 1): "Fête du travail", d(5, 8): "Victoire 1945", d(7, 14): "Fête nationale",
                    d(8, 15): "Assomption", d(11, 1): "Toussaint", d(11, 11): "Armistice"})
    elif area == "DE_LU":
        hol.update({e(-2): "Vendredi saint", d(5, 1): "Fête du travail", d(10, 3): "Unité allemande", d(12, 26): "Saint-Étienne"})
    elif area == "BE":
        hol.update({d(5, 1): "Fête du travail", d(7, 21): "Fête nationale", d(8, 15): "Assomption",
                    d(11, 1): "Toussaint", d(11, 11): "Armistice"})
    elif area == "NL":
        kd = d(4, 27) if d(4, 27).weekday() != 6 else d(4, 26)
        hol.update({kd: "Fête du Roi", d(12, 26): "2e jour de Noël"})
        if year % 5 == 0:
            hol[d(5, 5)] = "Libération"
    return hol


def holidays_table(areas: list[str], start_date: str, end_date: str) -> pd.DataFrame:
    """Table (market_area, delivery_date_local, holiday_name) couvrant la période (+/- 1 an)."""
    years = range(pd.Timestamp(start_date).year - 1, pd.Timestamp(end_date).year + 2)
    rows = [(a, pd.Timestamp(day), name) for a in areas for y in years for day, name in national_holidays(a, y).items()]
    return pd.DataFrame(rows, columns=["market_area", "delivery_date_local", "holiday_name"])


def day_length_hours(dates: pd.Series | pd.DatetimeIndex, tz: str) -> np.ndarray:
    """Durée en heures (23, 24 ou 25) de chaque journée locale `dates` (minuit naïf) dans le fuseau `tz`."""
    idx = pd.DatetimeIndex(dates)
    start = idx.tz_localize(tz)
    end = (idx + pd.Timedelta(days=1)).tz_localize(tz)
    return ((end - start) / pd.Timedelta(hours=1)).to_numpy().round().astype(int)


def local_midnight_utc(dates: pd.Series | pd.DatetimeIndex, tz: str) -> pd.DatetimeIndex:
    """Minuit local de chaque date, exprimé en UTC."""
    return pd.DatetimeIndex(dates).tz_localize(tz).tz_convert("UTC")


def local_time_to_utc(dates: pd.Series, days_before: int, hhmm: str, tz: str) -> pd.Series:
    """Horodatage UTC de « (date - days_before jours) à hhmm, heure de `tz` », vectorisé sur des dates uniques."""
    uniq = pd.DatetimeIndex(pd.Series(dates).drop_duplicates())
    stamps = (uniq - pd.Timedelta(days=days_before) + pd.Timedelta(hhmm + ":00")).tz_localize(
        tz, ambiguous=False, nonexistent="shift_forward").tz_convert("UTC")
    return pd.Series(dates).map(dict(zip(uniq, stamps)))


def add_local_time(df: pd.DataFrame, market_areas: dict, ts_col: str = "delivery_datetime_utc") -> pd.DataFrame:
    """Ajoute l'heure locale (naïve), la date locale, la durée du jour local, le décalage UTC et un libellé ISO local."""
    df = df.copy()
    local = pd.Series(pd.NaT, index=df.index, dtype="datetime64[ns]")
    offset = pd.Series(0, index=df.index, dtype="int64")
    day_len = pd.Series(24, index=df.index, dtype="int64")
    for area, cfg in market_areas.items():
        m = (df["market_area"] == area).to_numpy()
        if not m.any():
            continue
        utc = df.loc[m, ts_col]
        loc = utc.dt.tz_convert(cfg["tz"]).dt.tz_localize(None)
        local[m] = loc.astype("datetime64[ns]")
        offset[m] = ((loc - utc.dt.tz_localize(None)) / pd.Timedelta(hours=1)).round().astype("int64")
        dates = loc.dt.normalize()
        uniq = dates.drop_duplicates()
        day_len[m] = dates.map(dict(zip(uniq, day_length_hours(uniq, cfg["tz"])))).to_numpy()
    df["delivery_datetime_local"] = local
    df["delivery_date_local"] = local.dt.normalize()
    df["utc_offset_h"] = offset
    df["day_length_h"] = day_len
    sign = np.where(offset >= 0, "+", "-")
    df["delivery_datetime_local_iso"] = (local.dt.strftime("%Y-%m-%dT%H:%M:%S") + sign
                                         + offset.abs().astype(str).str.zfill(2) + ":00")
    return df
