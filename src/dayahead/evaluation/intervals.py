"""Intervalles de prévision P10/P50/P90 autour de la prévision centrale.

* statiques (`p10s_<m>`...) : quantiles des résidus de VALIDATION par (zone, heure locale), figés ensuite ;
* conformes glissants (`p10_<m>`... : intervalles officiels) : pour le jour D, quantiles des résidus HORS ÉCHANTILLON
  des `window_days` jours précédents (D-window .. D-1) de la même zone. À D-1 11:00 les prix jusqu'à D-1 sont
  connus, donc ces résidus le sont aussi. Ils s'adaptent aux changements de régime ; P50 corrige le biais récent.
La couverture n'est probante que sur le TEST.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def _labels(quantiles: list[float]) -> list[str]:
    return [f"p{int(round(q * 100))}" for q in quantiles]


def add_empirical_intervals(df: pd.DataFrame, pred_cols: dict[str, str], target: str,
                            quantiles: list[float], calib_dataset: str = "val", suffix: str = "s") -> pd.DataFrame:
    df = df.copy()
    calib = df[df.dataset == calib_dataset]
    for m, col in pred_cols.items():
        res = (calib[target] - calib[col]).groupby([calib.market_area, calib.hour_local]).quantile(quantiles).unstack()
        res.columns = _labels(quantiles)
        j = df[["market_area", "hour_local"]].merge(res, left_on=["market_area", "hour_local"], right_index=True, how="left")
        for q in res.columns:
            df[f"{q}{suffix}_{m}"] = df[col].to_numpy() + j[q].to_numpy()
    return df


def add_rolling_conformal_intervals(df: pd.DataFrame, pred_cols: dict[str, str], target: str, quantiles: list[float],
                                    window_days: int = 28, min_obs: int = 168) -> pd.DataFrame:
    """Intervalles conformes glissants (voir docstring du module). Lignes sans historique suffisant : NaN."""
    df = df.copy()
    labels = _labels(quantiles)
    days = df["delivery_date_local"]
    for m, col in pred_cols.items():
        out = {q: np.full(len(df), np.nan) for q in labels}
        resid = (df[target] - df[col]).to_numpy()
        for _, idx in df.groupby("market_area").indices.items():
            d = days.to_numpy()[idx]
            r = resid[idx]
            order = np.argsort(d, kind="stable")
            d, r, idx = d[order], r[order], idx[order]
            uniq = np.unique(d)
            for day in uniq:
                lo = day - np.timedelta64(window_days, "D")
                mask = (d >= lo) & (d < day) & ~np.isnan(r)
                if mask.sum() < min_obs:
                    continue
                qs = np.quantile(r[mask], quantiles)
                rows = idx[d == day]
                for q, v in zip(labels, qs):
                    out[q][rows] = v
        for q in labels:
            df[f"{q}_{m}"] = df[col].to_numpy() + out[q]
    return df


def coverage_table(df: pd.DataFrame, pred_cols: dict[str, str], target: str) -> pd.DataFrame:
    """Couverture P10-P90 (cible 80 %) et largeur moyenne, intervalles statiques et conformes glissants.
    Calculée sur les lignes où l'intervalle existe."""
    rows = []
    for m in pred_cols:
        for method, lo, hi in [("statique", f"p10s_{m}", f"p90s_{m}"), ("conforme glissant", f"p10_{m}", f"p90_{m}")]:
            if lo not in df:
                continue
            for ds, gd in df.groupby("dataset"):
                for area, g in [("ALL", gd)] + list(gd.groupby("market_area")):
                    g = g[g[lo].notna() & g[hi].notna()]
                    if g.empty:
                        continue
                    inside = (g[target] >= g[lo]) & (g[target] <= g[hi])
                    rows.append((m, method, area, ds, len(g), round(100 * inside.mean(), 1), round((g[hi] - g[lo]).mean(), 1)))
    return pd.DataFrame(rows, columns=["model_name", "method", "market_area", "dataset", "n", "coverage_p10_p90_pct",
                                       "mean_width_eur_mwh"])


def rolling_coverage(df: pd.DataFrame, model: str, target: str) -> pd.DataFrame:
    """Couverture mensuelle des deux méthodes pour un modèle (suivi de la stabilité dans le temps)."""
    out = []
    for method, lo, hi in [("statique", f"p10s_{model}", f"p90s_{model}"), ("conforme glissant", f"p10_{model}", f"p90_{model}")]:
        g = df[df[lo].notna()]
        inside = ((g[target] >= g[lo]) & (g[target] <= g[hi])).astype(float)
        cov = inside.groupby(g.delivery_date_local.dt.to_period("M").dt.to_timestamp()).mean() * 100
        out.append(cov.rename("coverage_pct").reset_index().assign(method=method, model_name=model))
    return pd.concat(out, ignore_index=True)
