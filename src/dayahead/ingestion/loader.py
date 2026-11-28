"""Ingestion (bronze) : prix et prévisions J-1 au pas natif + clôtures des combustibles, en mode incrémental.

Toute autre source peut être branchée en produisant les tables standard ci-dessous (voir `validate_raw`) :
aucune colonne n'est devinée.
"""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from .energy_charts import EnergyChartsClient, fetch_range
from .fuels import fetch_daily_closes, fuel_daily_table
from .store import RawStore

log = logging.getLogger(__name__)

RAW_PRICE_COLUMNS = ["market_area", "delivery_datetime_utc"]        # + target_col
RAW_FC_COLUMNS = ["market_area", "delivery_datetime_utc", "variable", "value"]


@dataclass
class RawInputs:
    price: pd.DataFrame          # market_area, delivery_datetime_utc, <target>
    forecasts: pd.DataFrame      # market_area, delivery_datetime_utc, variable, value (format long)
    fuels: pd.DataFrame          # trade_date, ttf_close, eua_close, srmc_ccgt_close (vide si désactivé)
    fuel_series: dict[str, pd.DataFrame]


def _period_filter(df: pd.DataFrame, tz: str, start: str, end: str) -> pd.DataFrame:
    lo = pd.Timestamp(start, tz=tz).tz_convert("UTC")
    hi = pd.Timestamp(pd.Timestamp(end) + pd.Timedelta(days=1), tz=tz).tz_convert("UTC")
    return df[(df.delivery_datetime_utc >= lo) & (df.delivery_datetime_utc < hi)]


def load_inputs(config: dict, refresh: bool = False, client: EnergyChartsClient | None = None) -> RawInputs:
    """Met à jour le stockage brut (seules les dates manquantes sont téléchargées) et renvoie les données de la période."""
    if config.get("source_mode", "energy_charts_api") != "energy_charts_api":
        raise NotImplementedError("Seule la source publique 'energy_charts_api' est implémentée")
    ing = config["ingestion"]
    store = RawStore(ing["store_dir"])
    client = client or EnergyChartsClient(pause_s=ing["pause_s"])
    refresh_days = 10_000 if refresh else ing["refresh_last_days"]
    target, start, end, t0 = config["target_col"], config["start_date"], config["end_date"], time.time()

    price_frames, fc_frames = [], []
    for area, cfg in config["market_areas"].items():
        for kind in ["price"] + list(config["fundamental_forecasts"]):
            series = f"price_{area}" if kind == "price" else f"fc_{area}_{kind}"
            fetch = lambda a, b, k=kind, c=cfg: fetch_range(client, k, c, a, b, ing["chunk_months"])
            df = store.update(series, fetch, start, end, ["delivery_datetime_utc"], refresh_days)
            if df.empty:
                continue
            df = _period_filter(df, cfg["tz"], start, end).assign(market_area=area)
            if kind == "price":
                price_frames.append(df.rename(columns={"value": target}))
            else:
                fc_frames.append(df.assign(variable=kind))
    log.info("Energy-Charts : %d requêtes, %.0f s", client.n_requests, time.time() - t0)

    fuel_series, fuels = {}, pd.DataFrame(columns=["trade_date"])
    fcfg = config.get("fuels", {})
    if fcfg.get("enabled"):
        # 30 jours de marge avant le début : la feature lit une clôture de D-2 (et D-9 pour la variation)
        f_start = (pd.Timestamp(start) - pd.Timedelta(days=30)).strftime("%Y-%m-%d")
        for name, s in fcfg["series"].items():
            try:
                fuel_series[name] = store.update(f"fuel_{name}", lambda a, b, t=s["ticker"]: fetch_daily_closes(t, a, b),
                                                 f_start, end, ["trade_date"], refresh_days)
            except Exception as e:                      # source indisponible : le pipeline continue sans ce combustible
                log.warning("Combustible %s indisponible (%s) : features correspondantes vides", name, e)
        fuels = fuel_daily_table(fuel_series, fcfg["ccgt_efficiency"], fcfg["ccgt_emission_t_per_mwh"])

    raw_price = pd.concat(price_frames, ignore_index=True)[RAW_PRICE_COLUMNS + [target]]
    raw_fc = (pd.concat(fc_frames, ignore_index=True)[RAW_FC_COLUMNS] if fc_frames
              else pd.DataFrame(columns=RAW_FC_COLUMNS).astype({"delivery_datetime_utc": "datetime64[ns, UTC]"}))
    validate_raw(raw_price, raw_fc, target)
    return RawInputs(raw_price, raw_fc, fuels, fuel_series)


def seed_store(raw_price: pd.DataFrame, raw_fc: pd.DataFrame, config: dict, start: str, end: str) -> None:
    """Importe des données déjà téléchargées (ex. ancien cache) dans le stockage incrémental, couverture [start, end]."""
    store, target = RawStore(config["ingestion"]["store_dir"]), config["target_col"]
    for area in config["market_areas"]:
        p = raw_price[raw_price.market_area == area][["delivery_datetime_utc", target]].rename(columns={target: "value"})
        store.write(f"price_{area}", p.reset_index(drop=True), start, end)
        for v in config["fundamental_forecasts"]:
            f = raw_fc[(raw_fc.market_area == area) & (raw_fc.variable == v)][["delivery_datetime_utc", "value"]]
            store.write(f"fc_{area}_{v}", f.dropna().reset_index(drop=True), start, end)


def validate_raw(raw_price: pd.DataFrame, raw_fc: pd.DataFrame, target: str) -> None:
    """Arrête le pipeline si une donnée indispensable manque (colonnes, type des horodatages, prix non nuls)."""
    missing = [c for c in RAW_PRICE_COLUMNS + [target] if c not in raw_price.columns]
    missing += [f"forecasts.{c}" for c in RAW_FC_COLUMNS if c not in raw_fc.columns]
    if missing:
        raise ValueError(f"Colonnes indispensables manquantes : {missing}")
    for name, df in [("prix", raw_price), ("prévisions", raw_fc)]:
        if len(df) and str(getattr(df["delivery_datetime_utc"].dt, "tz", None)) != "UTC":
            raise ValueError(f"Table {name} : delivery_datetime_utc doit être un horodatage tz-aware en UTC")
    if raw_price[target].notna().sum() == 0:
        raise ValueError("Aucun prix non nul : arrêt")


def schema_mapping_table(raw_fc: pd.DataFrame, config: dict, fuels: pd.DataFrame | None = None) -> pd.DataFrame:
    """Statut de chaque variable du schéma attendu (présente, partielle, dérivée, absente)."""
    areas = list(config["market_areas"])
    cov = raw_fc.dropna(subset=["value"]).groupby(["market_area", "variable"]).size().to_dict()

    def fc_status(v: str) -> str:
        ok = [a for a in areas if cov.get((a, v), 0) > 0]
        return "PRÉSENT (toutes zones)" if len(ok) == len(areas) else (f"PARTIEL ({', '.join(ok)})" if ok else "ABSENT")

    def fuel_status(c: str) -> str:
        return "PRÉSENT" if fuels is not None and c in fuels and fuels[c].notna().any() else "ABSENT"

    rows = [
        (config["target_col"], "Cible", "Energy-Charts /price (EUR/MWh)", "PRÉSENT", "Indispensable"),
        ("market_area", "Dimension", "Code de zone (configuration)", "PRÉSENT", "Indispensable"),
        ("delivery_datetime_utc", "Dimension", "unix_seconds (début de période, UTC)", "PRÉSENT", "Indispensable"),
        ("delivery_datetime_local", "Dimension", "Dérivé avec le fuseau de la zone", "DÉRIVÉ", ""),
        ("forecast_creation_datetime_utc", "Dimension", "Règle : D-1 11:00 Europe/Brussels", "DÉRIVÉ (hypothèse)", ""),
        ("load_forecast_mw", "Consommation", "public_power_forecast load day-ahead", fc_status("load"), "Fortement recommandé"),
        ("solar_forecast_mw", "Production", "public_power_forecast solar day-ahead", fc_status("solar"), "Fortement recommandé"),
        ("wind_onshore_forecast_mw", "Production", "public_power_forecast wind_onshore day-ahead", fc_status("wind_onshore"), "Fortement recommandé"),
        ("wind_offshore_forecast_mw", "Production", "public_power_forecast wind_offshore day-ahead", fc_status("wind_offshore"), ""),
        ("Prix du gaz (TTF)", "Combustibles", "Yahoo Finance TTF=F (clôture, D-2)", fuel_status("ttf_close"), "Recommandé"),
        ("Prix du CO2 (EUA)", "Combustibles", "Yahoo Finance CO2.L (clôture, D-2)", fuel_status("eua_close"), "Recommandé"),
        ("Météo prévue (T°, vent, rayonnement, nuages, pluie, pression)", "Météo", "-", "ABSENT", "Recommandé"),
        ("Nucléaire / thermique / hydraulique prévus, disponibilités", "Production", "-", "ABSENT", "Recommandé (FR)"),
        ("Échanges et capacités d'interconnexion", "Complémentaire", "-", "ABSENT", ""),
        ("Prix historiques des pays voisins", "Complémentaire", "Energy-Charts /price des autres zones", "PRÉSENT", ""),
    ]
    return pd.DataFrame(rows, columns=["variable_attendue", "famille", "source", "statut", "criticité"])


def legacy_cache_files(config: dict) -> list[Path]:
    """Anciens fichiers de cache (avant l'ingestion incrémentale)."""
    return sorted(Path(config["paths"]["cache_dir"]).glob("price_*.parquet"))
