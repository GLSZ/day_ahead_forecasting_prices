"""Chargement et validation de la configuration centralisée (configs/step1.yaml)."""
from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "step1.yaml"

REQUIRED_KEYS = [
    "market_areas", "start_date", "end_date", "target_col", "horizon_days", "model_freq_min",
    "forecast_creation_local_time", "forecast_creation_tz", "availability_rules", "split",
]

# Clés techniques communes à toutes les tables
KEYS = ["market_area", "delivery_datetime_utc"]


def load_config(path: str | Path | None = None, *, start_date: str | None = None, end_date: str | None = None,
                areas: list[str] | None = None, **overrides: Any) -> dict:
    """Lit le YAML, applique les surcharges éventuelles, puis valide et complète la configuration.

    `areas` restreint les zones de marché (ex. ["FR"]) ; les autres surcharges remplacent les clés de premier niveau.
    """
    with open(path or DEFAULT_CONFIG_PATH, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if start_date:
        cfg["start_date"] = start_date
    if end_date:
        cfg["end_date"] = end_date
    if areas:
        unknown = set(areas) - set(cfg["market_areas"])
        if unknown:
            raise ValueError(f"Zones inconnues dans la configuration : {sorted(unknown)}")
        cfg["market_areas"] = {a: cfg["market_areas"][a] for a in areas}
    cfg.update(overrides)
    return finalize_config(cfg)


def finalize_config(cfg: dict) -> dict:
    """Valide la configuration et résout les valeurs dérivées (date de fin, chemins, disponibilité stricte)."""
    cfg = copy.deepcopy(cfg)
    missing = [k for k in REQUIRED_KEYS if k not in cfg]
    if missing:
        raise ValueError(f"Clés de configuration manquantes : {missing}")

    if str(cfg["end_date"]).lower() == "auto":
        today = pd.Timestamp.now(tz="Europe/Brussels").normalize().tz_localize(None)
        cfg["end_date"] = (today - pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    if pd.Timestamp(cfg["start_date"]) >= pd.Timestamp(cfg["end_date"]):
        raise ValueError("start_date doit précéder end_date")

    split = cfg["split"]
    if abs(sum(split.values()) - 1) > 1e-9 or set(split) != {"train", "val", "test"}:
        raise ValueError("split doit contenir train/val/test et sommer à 1")

    cfg["technical_price_bounds"] = tuple(cfg.get("technical_price_bounds", (-500.0, 4000.0)))
    if cfg.get("strict_availability"):
        cfg["availability_rules"]["res_fc"]["time"] = "18:00"

    paths = cfg.setdefault("paths", {})
    for key, default in [("cache_dir", "data/cache"), ("output_dir", "outputs")]:
        p = Path(paths.get(key) or default)
        paths[key] = str(p if p.is_absolute() else PROJECT_ROOT / p)
    ing = cfg.setdefault("ingestion", {})
    store = Path(ing.get("store_dir") or "data/raw")
    ing["store_dir"] = str(store if store.is_absolute() else PROJECT_ROOT / store)
    ing.setdefault("refresh_last_days", 3)
    ing.setdefault("pause_s", 1.0)
    ing.setdefault("chunk_months", 12)
    cfg.setdefault("fuels", {"enabled": False})
    cfg.setdefault("models", {"ridge": {"kind": "ridge", "scope": "zone"}})
    cfg.setdefault("rolling", {"enabled": False, "models": []})
    cfg.setdefault("conformal", {"window_days": 28, "min_obs": 168})
    cfg.setdefault("shap_sample", 3000)
    unknown = set(cfg["rolling"].get("models", [])) - set(cfg["models"])
    if unknown:
        raise ValueError(f"rolling.models contient des modèles non déclarés : {sorted(unknown)}")
    cfg.setdefault("mlflow", {"enabled": False})
    cfg.setdefault("delta_output", {"catalog": None, "schema": None, "table_prefix": "dap_"})
    cfg.setdefault("seed", 42)
    return cfg
