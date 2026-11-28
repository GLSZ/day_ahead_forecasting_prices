"""Préparation (silver) : dédoublonnage, agrégation horaire, grille complète, indicateurs de qualité.

Stratégie explicite :
* doublons d'horodatage : moyenne des valeurs, nombre de lignes sources et écart conservés ;
* granularité 60 / 15 min : moyenne horaire, heure partielle signalée, pas natif conservé ;
* pas absents : grille horaire UTC complète, cible jamais imputée (`is_missing_target`) ;
* pics et prix négatifs : conservés, seulement signalés.
"""
from __future__ import annotations

import pandas as pd

from ..config import KEYS
from .calendar import add_local_time, local_midnight_utc, local_time_to_utc


def native_step_minutes(df: pd.DataFrame, ts_col: str = "delivery_datetime_utc") -> pd.Series:
    """Pas natif de chaque ligne : écart avec l'horodatage suivant de la zone (ou précédent pour la dernière)."""
    df = df.sort_values(["market_area", ts_col])
    g = df.groupby("market_area")[ts_col]
    nxt = (g.shift(-1) - df[ts_col]) / pd.Timedelta(minutes=1)
    prv = (df[ts_col] - g.shift(1)) / pd.Timedelta(minutes=1)
    return nxt.fillna(prv).reindex(df.index)


def hourly_grid(market_areas: dict, start_date: str, end_date: str) -> pd.DataFrame:
    """Grille horaire UTC complète par zone, du minuit local de start_date au minuit local suivant end_date (exclu)."""
    frames = []
    for area, cfg in market_areas.items():
        lo = local_midnight_utc([pd.Timestamp(start_date)], cfg["tz"])[0]
        hi = local_midnight_utc([pd.Timestamp(end_date) + pd.Timedelta(days=1)], cfg["tz"])[0] - pd.Timedelta(hours=1)
        frames.append(pd.DataFrame({"market_area": area, "delivery_datetime_utc": pd.date_range(lo, hi, freq="h")}))
    return pd.concat(frames, ignore_index=True)


def expected_hours(market_areas: dict, start_date: str, end_date: str) -> dict[str, int]:
    out = {}
    for area, cfg in market_areas.items():
        lo = pd.Timestamp(start_date, tz=cfg["tz"])
        hi = pd.Timestamp(pd.Timestamp(end_date) + pd.Timedelta(days=1), tz=cfg["tz"])
        out[area] = int((hi - lo).total_seconds() // 3600)
    return out


def prepare_hourly(raw_price: pd.DataFrame, raw_fc: pd.DataFrame, config: dict) -> pd.DataFrame:
    """Construit la table horaire propre : une ligne par (zone, heure UTC), cible non imputée, indicateurs qualité."""
    T, areas = config["target_col"], config["market_areas"]
    lo_b, hi_b = config["technical_price_bounds"]

    # 1. Dédoublonnage au pas natif
    p = (raw_price.groupby(KEYS)[T].agg(["mean", "size", "max", "min"])
         .rename(columns={"mean": T, "size": "n_src_rows"}).reset_index())
    p["dup_spread"] = p.pop("max") - p.pop("min")
    p["src_step"] = native_step_minutes(p)

    # 2. Agrégation horaire
    p["delivery_datetime_utc"] = p["delivery_datetime_utc"].dt.floor("h")
    p["has_dup"] = (p["n_src_rows"] > 1).astype(int)
    hourly = p.groupby(KEYS).agg(**{T: (T, "mean"), "n_sub_steps": (T, "count"), "src_step": ("src_step", "min"),
                                    "had_duplicates": ("has_dup", "max"), "dup_spread": ("dup_spread", "max")}).reset_index()
    hourly["source_time_step_min"] = hourly.pop("src_step").clip(upper=60)
    hourly["is_partial_hour"] = (hourly["n_sub_steps"] < 60 / hourly["source_time_step_min"]).astype(int)

    fc = raw_fc.assign(delivery_datetime_utc=raw_fc["delivery_datetime_utc"].dt.floor("h"))
    fc = fc.pivot_table(index=KEYS, columns="variable", values="value", aggfunc="mean")
    fc = fc.reindex(columns=config["fundamental_forecasts"]).add_suffix("_fc_mw").reset_index()
    fc.columns.name = None

    # 3. Grille complète + jointures
    clean = (hourly_grid(areas, config["start_date"], config["end_date"])
             .merge(hourly, on=KEYS, how="left", validate="one_to_one")
             .merge(fc, on=KEYS, how="left", validate="one_to_one"))
    clean = add_local_time(clean, areas)

    # 4. Moment de création de la prévision (D - horizon, heure fixe)
    clean["time_step"] = config["model_freq_min"]
    clean["forecast_creation_datetime_utc"] = local_time_to_utc(
        clean["delivery_date_local"], config["horizon_days"], config["forecast_creation_local_time"],
        config["forecast_creation_tz"])

    # 5. Indicateurs (signalement uniquement ; médiane/MAD calculées sur toute la période car ce n'est pas une feature)
    med = clean.groupby("market_area")[T].transform("median")
    mad = (clean[T] - med).abs().groupby(clean["market_area"]).transform("median")
    clean["is_missing_target"] = clean[T].isna().astype(int)
    clean["is_outside_tech_bounds"] = ((clean[T] < lo_b) | (clean[T] > hi_b)).astype(int)
    clean["is_extreme_robust"] = ((clean[T] - med).abs() > 10 * 1.4826 * mad).astype(int)
    clean["is_negative_price"] = (clean[T] < 0).astype(int)
    for c in ["n_sub_steps", "had_duplicates", "is_partial_hour"]:
        clean[c] = clean[c].fillna(0).astype(int)
    return clean.sort_values(KEYS).reset_index(drop=True)


def post_clean_checks(clean: pd.DataFrame, config: dict) -> pd.DataFrame:
    """Contrôles après nettoyage. Lève une erreur si la clé n'est pas unique ou si la grille n'est pas exacte."""
    fc_cols = [f"{v}_fc_mw" for v in config["fundamental_forecasts"]]
    chk = clean.groupby("market_area").agg(
        n_hours=("delivery_datetime_utc", "size"), n_unique_keys=("delivery_datetime_utc", "nunique"),
        n_missing_target=("is_missing_target", "sum"), n_partial_hours=("is_partial_hour", "sum"),
        n_hours_with_duplicates=("had_duplicates", "sum"), n_negative=("is_negative_price", "sum"),
        n_extreme_flag=("is_extreme_robust", "sum"), n_outside_bounds=("is_outside_tech_bounds", "sum"))
    for c in fc_cols:
        chk[f"pct_null_{c}"] = clean.groupby("market_area")[c].apply(lambda s: round(100 * s.isna().mean(), 2))
    chk["n_expected_hours"] = chk.index.map(expected_hours(config["market_areas"], config["start_date"], config["end_date"]))
    if not (chk["n_hours"] == chk["n_unique_keys"]).all():
        raise AssertionError("Clé (zone, heure UTC) non unique après nettoyage")
    if not (chk["n_hours"] == chk["n_expected_hours"]).all():
        raise AssertionError("La grille horaire ne couvre pas exactement la période")
    return chk.reset_index()
