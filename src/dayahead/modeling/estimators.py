"""Spécifications des modèles (lues dans la configuration) et construction des estimateurs.

* linéaires (ridge, elasticnet) : imputation par la médiane du train + indicateurs -> standardisation -> modèle ;
* lgbm : LightGBM (gère nativement les valeurs manquantes, aucune normalisation) ;
* scope « zone » : un modèle par zone ; scope « global » : un modèle pour toutes les zones, avec la zone
  encodée comme variable catégorielle (`zone`).
* anchor : la cible devient (prix - ancre) ; la prévision est reconstruite en ajoutant l'ancre.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from itertools import product

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import ElasticNet, Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ZONE_COL = "zone"


@dataclass
class ModelSpec:
    name: str
    kind: str                     # ridge | elasticnet | lgbm
    scope: str = "zone"           # zone | global
    anchor: str | None = None
    grid: list[dict] = field(default_factory=list)
    fixed: dict = field(default_factory=dict)
    seed: int = 42

    @property
    def is_linear(self) -> bool:
        return self.kind in ("ridge", "elasticnet")


def specs_from_config(config: dict, names: list[str] | None = None) -> list[ModelSpec]:
    grids = {
        "ridge": [{"alpha": a} for a in config["ridge_alphas"]],
        "elasticnet": [{"alpha": a, "l1_ratio": l} for a, l in product(config["enet_grid"]["alpha"], config["enet_grid"]["l1_ratio"])],
        "lgbm": [dict(g) for g in config.get("lgbm_grid", [{}])],
    }
    fixed = {"ridge": {}, "elasticnet": {"max_iter": 5000, "tol": 1e-3}, "lgbm": dict(config.get("lgbm_fixed", {}))}
    specs = []
    for name, m in config["models"].items():
        if names is not None and name not in names:
            continue
        if m["kind"] not in grids:
            raise ValueError(f"Type de modèle inconnu : {m['kind']}")
        if m.get("scope", "zone") == "global" and m["kind"] != "lgbm":
            raise ValueError(f"{name} : le scope 'global' n'est implémenté que pour lgbm")
        specs.append(ModelSpec(name, m["kind"], m.get("scope", "zone"), m.get("anchor"), grids[m["kind"]],
                               fixed[m["kind"]], config["seed"]))
    return specs


def design_matrix(df: pd.DataFrame, cols: list[str], spec: ModelSpec, areas: list[str]) -> pd.DataFrame:
    X = df[cols]
    if spec.scope == "global":
        X = X.assign(**{ZONE_COL: pd.Categorical(df["market_area"], categories=areas)})
    return X


def make_estimator(spec: ModelSpec, params: dict, cols: list[str]):
    if spec.kind == "lgbm":
        from lightgbm import LGBMRegressor
        return LGBMRegressor(**spec.fixed, **params, random_state=spec.seed, verbose=-1)
    est = Ridge(random_state=spec.seed, **params) if spec.kind == "ridge" else ElasticNet(random_state=spec.seed, **spec.fixed, **params)
    pre = ColumnTransformer([("num", Pipeline([("imp", SimpleImputer(strategy="median", add_indicator=True)),
                                               ("sc", StandardScaler())]), cols)],
                            remainder="drop", verbose_feature_names_out=False)
    return Pipeline([("pre", pre), ("model", est)])


def target_of(df: pd.DataFrame, target: str, anchor: str | None) -> pd.Series:
    return df[target] - df[anchor] if anchor else df[target]


def fit_estimator(spec: ModelSpec, params: dict, cols: list[str], df: pd.DataFrame, target: str, areas: list[str]):
    y = target_of(df, target, spec.anchor)
    ok = y.notna().to_numpy()
    return make_estimator(spec, params, cols).fit(design_matrix(df[ok], cols, spec, areas), y[ok])


def predict_estimator(est, spec: ModelSpec, cols: list[str], df: pd.DataFrame, areas: list[str]) -> np.ndarray:
    pred = est.predict(design_matrix(df, cols, spec, areas))
    return pred + df[spec.anchor].to_numpy() if spec.anchor else pred
