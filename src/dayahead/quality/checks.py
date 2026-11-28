"""Contrôles de qualité sur les données brutes (pas natif) : tableau récapitulatif par zone.

Rien n'est supprimé ici : les anomalies sont mesurées, la stratégie de traitement est appliquée dans `preparation`.
"""
from __future__ import annotations

import pandas as pd

from ..preparation.calendar import add_local_time, day_length_hours
from ..preparation.clean import native_step_minutes


def _robust_extremes(s: pd.Series, z: float = 10.0) -> int:
    med = s.median()
    mad = (s - med).abs().median()
    return int(((s - med).abs() > z * 1.4826 * mad).sum())


def _granularity(g: pd.DataFrame) -> pd.Series:
    """Pas dominant par mois local, et ruptures de pas d'un mois à l'autre."""
    monthly = (g.dropna(subset=["step_min"]).groupby(g["delivery_datetime_local"].dt.to_period("M"))["step_min"]
               .agg(lambda s: int(s.mode().iloc[0])))
    breaks = [f"{m} : {int(p)} -> {int(s)} min" for (m, s), p in zip(monthly.items(), monthly.shift(1)) if pd.notna(p) and p != s]
    first15 = g.loc[g["step_min"] == 15, "delivery_datetime_utc"].min()
    return pd.Series({"granularities_min": ", ".join(str(x) for x in sorted(monthly.unique())),
                      "granularity_breaks": "; ".join(breaks), "first_15min_ts_utc": first15})


def daily_completeness(raw_local: pd.DataFrame, config: dict) -> pd.DataFrame:
    """Une ligne par (zone, jour local du calendrier) : observations, pas dominant, nombre attendu (23/24/25 h)."""
    T = config["target_col"]
    obs = (raw_local.dropna(subset=[T]).groupby(["market_area", "delivery_date_local"])
           .agg(n_obs=("delivery_datetime_utc", "nunique"), step=("step_min", lambda s: s.mode().iloc[0] if s.notna().any() else None))
           .reset_index())
    frames = []
    dates = pd.date_range(config["start_date"], config["end_date"], freq="D")
    for area, cfg in config["market_areas"].items():
        frames.append(pd.DataFrame({"market_area": area, "delivery_date_local": dates,
                                    "day_length_h": day_length_hours(dates, cfg["tz"])}))
    cal = pd.concat(frames, ignore_index=True).merge(obs, on=["market_area", "delivery_date_local"], how="left",
                                                     validate="one_to_one")
    cal["n_expected"] = cal["day_length_h"] * 60 / cal["step"]
    return cal


def price_quality_summary(raw_price: pd.DataFrame, config: dict) -> pd.DataFrame:
    """Tableau récapitulatif de qualité par zone : période, lignes, doublons, manquants, extrêmes, négatifs,
    granularité et ruptures, complétude journalière (y compris les journées de 23 et 25 h)."""
    T = config["target_col"]
    lo_b, hi_b = config["technical_price_bounds"]
    raw = raw_price.copy()
    raw["step_min"] = native_step_minutes(raw)
    raw = add_local_time(raw, config["market_areas"])

    basic = raw.groupby("market_area").agg(
        first_ts_utc=("delivery_datetime_utc", "min"), last_ts_utc=("delivery_datetime_utc", "max"),
        n_rows=(T, "size"), n_unique_ts=("delivery_datetime_utc", "nunique"),
        n_null_price=(T, lambda s: int(s.isna().sum())), n_negative=(T, lambda s: int((s < 0).sum())),
        pct_negative=(T, lambda s: round(100 * (s < 0).mean(), 2)), min_price=(T, "min"),
        p01=(T, lambda s: s.quantile(0.01)), median=(T, "median"), p99=(T, lambda s: s.quantile(0.99)),
        max_price=(T, "max"), n_outside_tech_bounds=(T, lambda s: int(((s < lo_b) | (s > hi_b)).sum())),
        n_extreme_robust_z10=(T, _robust_extremes))
    basic.insert(3, "n_duplicates", basic.pop("n_rows") - basic["n_unique_ts"])
    basic.insert(3, "n_rows", raw.groupby("market_area").size())
    basic = basic.drop(columns="n_unique_ts")

    gran = raw.groupby("market_area")[["delivery_datetime_local", "delivery_datetime_utc", "step_min"]].apply(_granularity)

    cal = daily_completeness(raw, config)
    days = cal.groupby("market_area").agg(
        n_calendar_days=("delivery_date_local", "size"),
        n_missing_days=("n_obs", lambda s: int(s.isna().sum())),
        n_incomplete_days=("n_obs", lambda s: int((s < cal.loc[s.index, "n_expected"]).sum())),
        n_overfull_days=("n_obs", lambda s: int((s > cal.loc[s.index, "n_expected"]).sum())),
        n_days_23h=("day_length_h", lambda s: int((s == 23).sum())),
        n_days_25h=("day_length_h", lambda s: int((s == 25).sum())))
    cal["missing_steps"] = (cal["n_expected"] - cal["n_obs"]).clip(lower=0)
    days["n_missing_steps_in_present_days"] = cal.groupby("market_area")["missing_steps"].sum().astype(int)
    dst = cal[(cal.day_length_h != 24) & (cal.n_obs == cal.n_expected)]
    days["n_dst_days_complete"] = dst.groupby("market_area").size().reindex(days.index, fill_value=0)

    out = basic.join(gran).join(days).reset_index()
    out["dq_run_utc"] = pd.Timestamp.now(tz="UTC").tz_localize(None)
    return out


def dst_days_detail(raw_price: pd.DataFrame, config: dict) -> pd.DataFrame:
    """Détail des journées de changement d'heure (23 ou 25 h) : contrôle visuel de complétude."""
    raw = raw_price.copy()
    raw["step_min"] = native_step_minutes(raw)
    cal = daily_completeness(add_local_time(raw, config["market_areas"]), config)
    return cal[cal.day_length_h != 24].reset_index(drop=True)


def forecast_quality_summary(raw_fc: pd.DataFrame) -> pd.DataFrame:
    """Qualité des prévisions J-1 (pas natif) par zone et par variable."""
    out = raw_fc.groupby(["market_area", "variable"]).agg(
        n_rows=("value", "size"), n_non_null=("value", "count"),
        first_ts=("delivery_datetime_utc", "min"), last_ts=("delivery_datetime_utc", "max"),
        min=("value", "min"), median=("value", "median"), max=("value", "max"),
        n_negative=("value", lambda s: int((s < 0).sum())))
    out["pct_null"] = (100 * (1 - out["n_non_null"] / out["n_rows"])).round(2)
    return out.round(1).reset_index()
