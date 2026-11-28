"""Registre des features : famille et sources utilisées, avec k = jour de livraison le plus récent consulté (D-k).

C'est ce registre que le contrôle anti-fuite confronte aux règles de disponibilité de la configuration.
Toute nouvelle feature DOIT y être déclarée, sinon elle ne peut pas entrer dans un modèle.
"""
from __future__ import annotations

import pandas as pd

CALENDAR_FEATURES = [
    "hour_local", "quarter_hour", "dow", "month", "year", "season", "is_weekend", "is_holiday", "is_offday",
    "is_peak_hour", "is_dst_change_day", "day_length_h", "hour_sin", "hour_cos", "dow_sin", "dow_cos",
    "month_sin", "month_cos", "doy_sin", "doy_cos",
]
PRICE_D1_FEATURES = [
    "price_samehour_mean_7d", "price_d1_mean", "price_d1_min", "price_d1_max", "price_d1_std", "price_d1_neg_share",
    "price_7d_mean", "price_7d_min", "price_7d_max", "price_7d_std",
]
PRODUCTION_FEATURES = [
    "solar_fc_mw", "wind_onshore_fc_mw", "wind_offshore_fc_mw", "wind_fc_mw", "res_fc_mw",
    "solar_fc_mw_dev28d", "wind_fc_mw_dev28d", "res_fc_mw_dev28d",
]
COMBINED_FEATURES = [
    "residual_load_fc_mw", "res_share_fc", "residual_load_fc_mw_dev28d", "residual_load_fc_d1h",
    "residual_load_fc_day_mean", "residual_load_fc_day_max", "residual_load_fc_day_min", "res_share_fc_day_mean",
    "rl_x_peak", "res_share_x_offday",
]


FUEL_FEATURES = ["ttf_eur_mwh", "eua_eur_t", "srmc_ccgt_eur_mwh", "ttf_chg_7d", "eua_chg_7d", "srmc_ccgt_chg_7d"]


def build_feature_registry(areas: list[str], fuel_lag_days: int | None = 2) -> dict[str, dict]:
    """Registre complet. `fuel_lag_days=None` : combustibles désactivés (non déclarés)."""
    reg = _base_registry(areas)
    if fuel_lag_days is not None:
        reg.update({f: {"family": "combustibles", "sources": [("fuel", fuel_lag_days)]} for f in FUEL_FEATURES})
        reg["srmc_x_rl_share"] = {"family": "combustibles x fondamentaux",
                                  "sources": [("fuel", fuel_lag_days), ("load_fc", 0), ("res_fc", 0)]}
    return reg


def registry_for_config(config: dict) -> dict[str, dict]:
    fuels = config.get("fuels", {})
    return build_feature_registry(list(config["market_areas"]), fuels.get("lag_days", 2) if fuels.get("enabled") else None)


def _base_registry(areas: list[str]) -> dict[str, dict]:
    reg = {f: {"family": "calendrier", "sources": [("calendar", 0)]} for f in CALENDAR_FEATURES}
    reg.update({f"price_lag_d{k}": {"family": "prix", "sources": [("price", k)]} for k in (1, 2, 7)})
    reg.update({f: {"family": "prix", "sources": [("price", 1)]} for f in PRICE_D1_FEATURES})
    reg.update({f"nb_price_lag_d1_{a}": {"family": "prix voisins", "sources": [("price", 1)]} for a in areas})
    reg.update({f: {"family": "consommation", "sources": [("load_fc", 0)]} for f in ["load_fc_mw", "load_fc_mw_dev28d"]})
    reg.update({f: {"family": "production", "sources": [("res_fc", 0)]} for f in PRODUCTION_FEATURES})
    reg.update({f: {"family": "fondamental combiné", "sources": [("load_fc", 0), ("res_fc", 0)]} for f in COMBINED_FEATURES})
    return reg


def registry_table(registry: dict[str, dict], features: pd.DataFrame | None = None) -> pd.DataFrame:
    rows = [(f, m["family"], ", ".join(f"{s}(D-{k})" for s, k in m["sources"]),
             str(features[f].dtype) if features is not None and f in features else "")
            for f, m in registry.items()]
    return pd.DataFrame(rows, columns=["feature", "famille", "sources", "type"])
