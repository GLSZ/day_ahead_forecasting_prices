"""Métriques d'évaluation. MAPE volontairement exclu : les prix peuvent être nuls, proches de zéro ou négatifs."""
from __future__ import annotations

import numpy as np
import pandas as pd

SEASONS = {0: "hiver", 1: "printemps", 2: "été", 3: "automne"}
MAIN_METRICS = ["mae", "rmse", "medae", "bias", "wape", "smape", "r2", "corr", "p90_abs_err", "max_abs_err",
                "sign_accuracy", "neg_recall", "high_recall", "high_mae", "peak_mae"]


def compute_metrics(g: pd.DataFrame, pred_col: str, target: str) -> dict[str, float]:
    """Métriques ponctuelles. `g` doit contenir la cible, la prévision, `high_thr` et `is_peak_hour`."""
    y, p = g[target].to_numpy(float), g[pred_col].to_numpy(float)
    n = len(y)
    if n == 0:
        return {}
    e = p - y
    ae = np.abs(e)
    den = (np.abs(y) + np.abs(p)) / 2
    mk = den > 1e-6
    thr = g["high_thr"].to_numpy(float)
    hi, phi = y >= thr, p >= thr
    neg, pneg = y < 0, p < 0
    peak = g["is_peak_hour"].to_numpy() == 1
    m = {"n": n, "mae": ae.mean(), "rmse": np.sqrt((e ** 2).mean()), "medae": np.median(ae), "bias": e.mean(),
         "wape": ae.sum() / max(np.abs(y).sum(), 1e-9), "smape": 100 * (ae[mk] / den[mk]).mean() if mk.any() else np.nan,
         "p90_abs_err": np.quantile(ae, 0.9), "max_abs_err": ae.max(),
         "r2": 1 - (e ** 2).sum() / ((y - y.mean()) ** 2).sum() if n > 1 and y.std() > 0 else np.nan,
         "corr": np.corrcoef(y, p)[0, 1] if n > 2 and y.std() > 0 and p.std() > 0 else np.nan,
         "sign_accuracy": (neg == pneg).mean(),
         "neg_recall": pneg[neg].mean() if neg.any() else np.nan,
         "neg_precision": neg[pneg].mean() if pneg.any() else np.nan,
         "high_recall": phi[hi].mean() if hi.any() else np.nan,
         "high_precision": hi[phi].mean() if phi.any() else np.nan,
         "high_mae": ae[hi].mean() if hi.any() else np.nan,
         "peak_mae": ae[peak].mean() if peak.any() else np.nan}
    return {k: float(v) for k, v in m.items()}


def segment_functions(target: str) -> dict:
    return {
        "all": lambda d: np.full(len(d), "all"),
        "season": lambda d: d["season"].map(SEASONS).to_numpy(),
        "day_type": lambda d: np.select([d.is_holiday == 1, d.is_weekend == 1], ["férié", "week-end"], "ouvré"),
        "hour_local": lambda d: d["hour_local"].astype(int).astype(str).str.zfill(2).to_numpy(),
        "price_regime": lambda d: np.select([d[target] < 0, d[target] >= d.high_thr], ["négatif", "élevé"], "normal"),
        "volatility": lambda d: np.where(d.eval_day_std_realized >= d.vol_thr, "forte", "normale"),
    }


def add_eval_thresholds(df: pd.DataFrame, target: str) -> tuple[pd.DataFrame, dict, dict]:
    """Seuils « prix élevé » et « forte volatilité » : P90 par zone, calculés sur le TRAIN uniquement."""
    tr = df[df.dataset == "train"]
    high = tr.groupby("market_area")[target].quantile(0.90).to_dict()
    vol = (tr.groupby(["market_area", "delivery_date_local"]).eval_day_std_realized.first()
           .groupby("market_area").quantile(0.90).to_dict())
    df = df.assign(high_thr=df.market_area.map(high), vol_thr=df.market_area.map(vol))
    return df, high, vol


def evaluate(df: pd.DataFrame, pred_cols: dict[str, str], dataset: str, target: str) -> pd.DataFrame:
    """Format long : modèle x zone (dont ALL) x jeu x segment x métrique."""
    rows, segs = [], segment_functions(target)
    for model, col in pred_cols.items():
        for area, ga in [("ALL", df)] + list(df.groupby("market_area")):
            for seg_type, fn in segs.items():
                for seg_val, g in ga.groupby(fn(ga)):
                    rows += [(model, area, dataset, seg_type, str(seg_val), k, v) for k, v in compute_metrics(g, col, target).items()]
    return pd.DataFrame(rows, columns=["model_name", "market_area", "dataset", "segment_type", "segment_value", "metric", "value"])


def comparison_table(metrics_long: pd.DataFrame, reference: str = "persistence_d1") -> pd.DataFrame:
    """Tableau comparatif modèle x zone x jeu, avec le gain de MAE par rapport à la persistance J-1."""
    comp = (metrics_long.query("segment_type == 'all' and metric in @MAIN_METRICS")
            .pivot_table(index=["dataset", "market_area", "model_name"], columns="metric", values="value")
            .reindex(columns=MAIN_METRICS).reset_index())
    ref = comp[comp.model_name == reference].set_index(["dataset", "market_area"])["mae"]
    comp[f"mae_skill_vs_{reference}_pct"] = 100 * (1 - comp.mae / comp.set_index(["dataset", "market_area"]).index.map(ref).to_numpy())
    return comp.sort_values(["dataset", "market_area", "mae"]).reset_index(drop=True)


def select_best_model(metrics_long: pd.DataFrame, metric: str = "mae") -> tuple[str, pd.Series]:
    """Sélection sur la VALIDATION, toutes zones confondues : le test n'intervient jamais."""
    val = metrics_long.query("dataset == 'val' and market_area == 'ALL' and segment_type == 'all' and metric == @metric")
    scores = val.set_index("model_name")["value"].sort_values()
    return scores.index[0], scores
