"""Entraînement : sélection des hyperparamètres par CV walk-forward sur le TRAIN, ajustement statique,
puis réentraînement glissant mensuel.

Statique : modèle ajusté sur le train -> prévisions train / val ; modèle ajusté sur train + val -> prévisions test.
Glissant  : au début de chaque mois de val + test, ré-estimation (hyperparamètres figés) avec les seules lignes
            dont la date de livraison est antérieure, puis prévision du mois. Colonnes `pred_<modèle>_roll`.
            À la date de ré-estimation b (prévision produite en b-1 à 11:00), les prix jusqu'à b-1 sont connus.
"""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .estimators import ModelSpec, fit_estimator, predict_estimator, specs_from_config
from .split import Split

log = logging.getLogger(__name__)
GLOBAL = "ALL"


@dataclass
class FittedModel:
    name: str
    area: str                       # zone, ou "ALL" pour un modèle global
    spec: ModelSpec
    est_train: object               # ajusté sur train
    est_final: object               # ajusté sur train + val (ou dernier ré-ajustement glissant)
    features: list[str]
    params: dict
    areas: list[str]
    cv: pd.DataFrame = field(default_factory=pd.DataFrame)
    final_fit_end: pd.Timestamp | None = None
    n_train: int = 0
    fit_seconds: float = 0.0

    @property
    def anchor(self) -> str | None:
        return self.spec.anchor

    def predict(self, df: pd.DataFrame, final: bool = True) -> np.ndarray:
        return predict_estimator(self.est_final if final else self.est_train, self.spec, self.features, df, self.areas)


def candidate_features(spec: ModelSpec, area: str, train_df: pd.DataFrame, model_features: list[str]) -> list[str]:
    """Retire, pour un modèle par zone, le prix voisin = propre zone (doublon de price_lag_d1) ; puis les colonnes
    vides ou constantes sur le train. L'ancre est toujours conservée comme feature."""
    cols = [c for c in model_features if spec.scope == "global" or c != f"nb_price_lag_d1_{area}"]
    cols = [c for c in cols if train_df[c].notna().any() and train_df[c].nunique(dropna=True) > 1]
    if spec.anchor and spec.anchor not in cols:
        cols.append(spec.anchor)
    return cols


def tune(spec: ModelSpec, trn: pd.DataFrame, cols: list[str], split: Split, target: str, areas: list[str]) -> tuple[dict, pd.DataFrame]:
    rows = []
    for params in spec.grid:
        maes = []
        for tr_d, va_d in split.cv_folds:
            a_, b_ = trn[trn.delivery_date_local.isin(tr_d)], trn[trn.delivery_date_local.isin(va_d)]
            est = fit_estimator(spec, params, cols, a_, target, areas)
            maes.append(np.nanmean(np.abs(predict_estimator(est, spec, cols, b_, areas) - b_[target].to_numpy())))
        rows.append({**params, "cv_mae": float(np.mean(maes)), "cv_mae_std": float(np.std(maes))})
    cv = pd.DataFrame(rows)
    return dict(spec.grid[int(cv.cv_mae.idxmin())]), cv        # types d'origine (int/float) conservés


def _groups(spec: ModelSpec, df: pd.DataFrame):
    return list(df.groupby("market_area")) if spec.scope == "zone" else [(GLOBAL, df)]


def fit_static(df: pd.DataFrame, split: Split, model_features: list[str], config: dict,
               specs: list[ModelSpec] | None = None) -> tuple[pd.DataFrame, dict[tuple[str, str], FittedModel], dict[str, str]]:
    target, areas, df = config["target_col"], list(config["market_areas"]), df.copy()
    models, pred_cols = {}, {}
    for spec in specs or specs_from_config(config):
        col = pred_cols[spec.name] = f"pred_{spec.name}"
        df[col] = np.nan
        for area, g in _groups(spec, df):
            t0 = time.time()
            trn, val = g[g.dataset == "train"], g[g.dataset == "val"]
            cols = candidate_features(spec, area, trn, model_features)
            params, cv = tune(spec, trn, cols, split, target, areas)
            trval = pd.concat([trn, val])
            m = FittedModel(spec.name, area, spec, fit_estimator(spec, params, cols, trn, target, areas),
                            fit_estimator(spec, params, cols, trval, target, areas), cols, params, areas, cv,
                            trval.delivery_date_local.max(), len(trn), round(time.time() - t0, 1))
            models[(spec.name, area)] = m
            for ds, final in [("train", False), ("val", False), ("test", True)]:
                rows = g[g.dataset == ds]
                if len(rows):
                    df.loc[rows.index, col] = m.predict(rows, final=final)
            log.info("%-12s %-5s best=%s cv_mae=%.2f (%d features, %.0f s)", spec.name, area, params, cv.cv_mae.min(),
                     len(cols), m.fit_seconds)
    return df, models, pred_cols


def refit_dates(split: Split) -> list[pd.Timestamp]:
    """Premier jour de la validation puis premier jour de chaque mois suivant, jusqu'à la fin du test."""
    start, end = pd.Timestamp(split.val_dates.min()), pd.Timestamp(split.test_dates.max())
    months = pd.date_range(start.to_period("M").to_timestamp() + pd.offsets.MonthBegin(1), end, freq="MS")
    return [start, *months]


def fit_rolling(df: pd.DataFrame, split: Split, config: dict, static_models: dict[tuple[str, str], FittedModel],
                names: list[str]) -> tuple[pd.DataFrame, dict[tuple[str, str], FittedModel], dict[str, str]]:
    """Réentraînement glissant mensuel des modèles `names` (hyperparamètres et features du modèle statique)."""
    target, areas, df = config["target_col"], list(config["market_areas"]), df.copy()
    window = config["rolling"].get("window_months")
    bounds = refit_dates(split) + [pd.Timestamp(split.test_dates.max()) + pd.Timedelta(days=1)]
    last, pred_cols = {}, {}
    for spec in specs_from_config(config, names):
        col = pred_cols[f"{spec.name}_roll"] = f"pred_{spec.name}_roll"
        df[col] = np.nan
        t0 = time.time()
        for area, g in _groups(spec, df):
            ref = static_models[(spec.name, area)]
            for b, nxt in zip(bounds[:-1], bounds[1:]):
                hist = g[g.delivery_date_local < b]
                if window:
                    hist = hist[hist.delivery_date_local >= b - pd.DateOffset(months=window)]
                est = fit_estimator(spec, ref.params, ref.features, hist, target, areas)
                rows = g[(g.delivery_date_local >= b) & (g.delivery_date_local < nxt)]
                if len(rows):
                    df.loc[rows.index, col] = predict_estimator(est, spec, ref.features, rows, areas)
            last[(f"{spec.name}_roll", area)] = FittedModel(f"{spec.name}_roll", area, spec, est, est, ref.features,
                                                            ref.params, areas, final_fit_end=hist.delivery_date_local.max(),
                                                            n_train=len(hist))
        log.info("%-16s %d ré-estimations mensuelles (%.0f s)", f"{spec.name}_roll", len(bounds) - 1, time.time() - t0)
    return df, last, pred_cols


def linear_coefficients(models: dict[tuple[str, str], FittedModel], name: str = "ridge", top: int = 12) -> pd.DataFrame:
    """Coefficients standardisés du modèle linéaire final, top `top` en valeur absolue par zone."""
    rows = []
    for (m, area), info in models.items():
        if m != name or not info.spec.is_linear:
            continue
        p = info.est_final
        rows += [(area, f, float(c)) for f, c in zip(p.named_steps["pre"].get_feature_names_out(), p.named_steps["model"].coef_)]
    out = pd.DataFrame(rows, columns=["market_area", "feature", "coef_std"])
    if out.empty:
        return out
    out["abs"] = out.coef_std.abs()
    return out.sort_values(["market_area", "abs"], ascending=[True, False]).groupby("market_area").head(top).drop(columns="abs")
