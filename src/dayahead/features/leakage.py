"""Contrôles anti-fuite (obligatoires avant toute modélisation).

(a) disponibilité : date de publication de chaque source vs date de création de la prévision ;
(b) perturbation : modifier les prix du jour D ne doit changer AUCUNE feature du jour D ;
(c) criblage statistique : corrélation quasi parfaite avec la cible = suspect.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..config import KEYS
from ..preparation.calendar import local_time_to_utc
from .build import build_features


def check_feature_availability(features: pd.DataFrame, registry: dict, rules: dict,
                               creation_col: str = "forecast_creation_datetime_utc") -> pd.DataFrame:
    """Pour chaque feature : disponibilité = (D - k - days_before) à l'heure de publication de la source.
    Une ligne viole la règle si disponibilité > création de la prévision. Décision OK / EXCLUE par feature."""
    base = features[["market_area", "delivery_date_local", creation_col]].drop_duplicates()
    res = {}
    for src, k in sorted({sk for m in registry.values() for sk in m["sources"]}):
        r = rules[src]
        if r["days_before"] is None:
            res[(src, k)] = {"nv": 0, "margin": None, "status": r["status"]}
            continue
        avail = local_time_to_utc(base["delivery_date_local"], k + r["days_before"], r["time"], r["tz"]).reset_index(drop=True)
        created = base[creation_col].reset_index(drop=True)
        margin_h = (created - avail) / pd.Timedelta(hours=1)
        res[(src, k)] = {"nv": int((avail > created).sum()), "margin": round(float(margin_h.min()), 2), "status": r["status"]}
    rows = []
    for f, m in registry.items():
        nv = sum(res[s]["nv"] for s in m["sources"])
        margins = [res[s]["margin"] for s in m["sources"] if res[s]["margin"] is not None]
        rows.append({"feature": f, "sources": ", ".join(f"{s}(D-{k})" for s, k in m["sources"]),
                     "availability_status": "/".join(sorted({res[s]["status"] for s in m["sources"]})),
                     "n_rows_violating": nv, "min_margin_hours": min(margins) if margins else None,
                     "decision": "OK" if nv == 0 else "EXCLUE"})
    return pd.DataFrame(rows)


def perturbation_leakage_test(clean: pd.DataFrame, holidays: pd.DataFrame, config: dict,
                              test_date, cols: list[str], fuel_daily: pd.DataFrame | None = None) -> tuple[dict, float]:
    """Multiplie les prix du jour D (x3 + 777) et reconstruit les features.
    Renvoie (features du jour D modifiées, effet propagé sur price_lag_d1 en D+1). Attendu : ({}, > 0)."""
    T = config["target_col"]
    d = pd.Timestamp(test_date).normalize()
    window = clean[clean.delivery_date_local.between(d - pd.Timedelta(days=40), d + pd.Timedelta(days=8))]
    pert = window.copy()
    pert.loc[pert.delivery_date_local == d, T] = pert.loc[pert.delivery_date_local == d, T] * 3 + 777

    def day_features(src, day):
        f = build_features(src, holidays, config, fuel_daily)
        return f[f.delivery_date_local == day].set_index(KEYS).sort_index()

    fb, fp = day_features(window, d), day_features(pert, d)
    changed = {}
    for c in cols:
        a, b = fb[c].astype(float).to_numpy(), fp[c].astype(float).to_numpy()
        same_nan = np.array_equal(np.isnan(a), np.isnan(b))
        diff = np.nanmax(np.abs(a - b)) if (~np.isnan(a)).any() else 0.0
        if diff > 1e-9 or not same_nan:
            changed[c] = float(diff)
    nxt = d + pd.Timedelta(days=1)
    nb_, np_ = day_features(window, nxt), day_features(pert, nxt)
    propagated = float(np.nanmax(np.abs(nb_["price_lag_d1"].to_numpy() - np_["price_lag_d1"].to_numpy())))
    return changed, propagated


def correlation_screen(features: pd.DataFrame, cols: list[str], target: str, threshold: float = 0.95,
                       sample_size: int = 40_000, seed: int = 42) -> tuple[pd.Series, list[str]]:
    """Corrélations absolues avec la cible (échantillon) et liste des features suspectes (|corr| > seuil)."""
    s = features[features[target].notna()]
    s = s.sample(n=min(sample_size, len(s)), random_state=seed)
    x = s[cols].astype(float)
    x = x.loc[:, x.std() > 0]                                  # colonnes constantes : corrélation indéfinie
    corr = x.corrwith(s[target]).abs().sort_values(ascending=False)
    return corr, corr[corr > threshold].index.tolist()


def run_leakage_checks(clean: pd.DataFrame, features: pd.DataFrame, holidays: pd.DataFrame,
                       registry: dict, config: dict, fuel_daily: pd.DataFrame | None = None) -> dict:
    """Enchaîne (a), (b), (c). Lève une AssertionError en cas de fuite. Renvoie le rapport et les features retenues."""
    report = check_feature_availability(features, registry, config["availability_rules"])
    model_features = report.loc[report.decision == "OK", "feature"].tolist()
    dates = features.delivery_date_local.sort_values()
    mid_date = dates.iloc[len(dates) // 2]
    changed, propagated = perturbation_leakage_test(clean, holidays, config, mid_date, model_features, fuel_daily)
    if changed:
        raise AssertionError(f"FUITE : features du jour D dépendant du prix du jour D : {changed}")
    if propagated <= 0:
        raise AssertionError("Le test de perturbation n'a pas propagé l'information à D+1 (test invalide)")
    corr, suspects = correlation_screen(features, model_features, config["target_col"], seed=config["seed"])
    return {"report": report, "model_features": model_features, "excluded": report.loc[report.decision != "OK", "feature"].tolist(),
            "perturbation_date": mid_date, "perturbation_propagated": propagated, "top_correlations": corr.head(10),
            "suspects": suspects}
