"""Explicabilité des modèles LightGBM : valeurs SHAP exactes (TreeSHAP natif de LightGBM, `pred_contrib=True`)
et importance par gain. Pour un modèle « delta », les contributions expliquent l'écart à l'ancre."""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..modeling.estimators import design_matrix
from ..modeling.training import FittedModel


def shap_values(model: FittedModel, df: pd.DataFrame) -> pd.DataFrame:
    """Contributions SHAP par ligne et par feature (+ colonne `_base_value`)."""
    X = design_matrix(df, model.features, model.spec, model.areas)
    contrib = model.est_final.predict(X, pred_contrib=True)
    return pd.DataFrame(contrib, columns=[*X.columns, "_base_value"], index=df.index)


def shap_tables(models: dict[tuple[str, str], FittedModel], test_df: pd.DataFrame, sample: int,
                seed: int, top: int = 20) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Pour chaque modèle LightGBM statique : importance (moyenne |SHAP|, gain) et un échantillon long
    (feature, valeur SHAP, valeur normalisée de la feature) pour un graphique de type « beeswarm »."""
    imp_rows, sample_rows = [], []
    for (name, area), m in models.items():
        if m.spec.kind != "lgbm":
            continue
        rows = test_df if area == "ALL" else test_df[test_df.market_area == area]
        rows = rows.sample(n=min(sample, len(rows)), random_state=seed)
        sv = shap_values(m, rows).drop(columns="_base_value")
        gain = pd.Series(m.est_final.booster_.feature_importance("gain"), index=m.est_final.booster_.feature_name())
        mean_abs = sv.abs().mean().sort_values(ascending=False)
        for f, v in mean_abs.items():
            imp_rows.append((name, area, f, float(v), float(gain.get(f, np.nan))))
        X = rows[[c for c in mean_abs.index[:top] if c in rows]]
        for f in X.columns:
            x = X[f].astype(float)
            rng = x.max() - x.min()
            norm = (x - x.min()) / rng if rng > 0 else x * 0
            sample_rows.append(pd.DataFrame({"model_name": name, "area": area, "feature": f, "shap": sv[f].to_numpy(),
                                             "feature_value": x.to_numpy(), "feature_value_norm": norm.to_numpy(),
                                             "market_area": rows["market_area"].to_numpy()}))
    imp = pd.DataFrame(imp_rows, columns=["model_name", "area", "feature", "mean_abs_shap", "gain"])
    smp = pd.concat(sample_rows, ignore_index=True) if sample_rows else pd.DataFrame()
    return imp, smp
