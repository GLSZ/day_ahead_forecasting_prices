"""Graphiques d'évaluation (jeu de TEST). Chaque fonction renvoie une figure matplotlib."""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ..config import KEYS

plt.rcParams.update({"figure.dpi": 90, "axes.grid": True, "grid.alpha": 0.3})
PRICE_BINS = [-np.inf, -20, 0, 25, 50, 75, 100, 150, 200, np.inf]


def _axes_list(axes):
    return list(np.atleast_1d(axes))


def plot_timeseries(t: pd.DataFrame, best: str, pred_col: str, target: str, n_days: int = 21):
    """Prix réel vs prévu sur les `n_days` derniers jours, avec P10-P90 et la persistance J-1."""
    areas = sorted(t.market_area.unique())
    last = sorted(t.delivery_date_local.unique())[-n_days:]
    fig, axes = plt.subplots(len(areas), 1, figsize=(15, 3 * len(areas)), sharex=True, squeeze=False)
    for ax, a in zip(axes[:, 0], areas):
        g = t[(t.market_area == a) & t.delivery_date_local.isin(last)].sort_values(KEYS)
        ax.fill_between(g.delivery_datetime_utc, g[f"p10_{best}"], g[f"p90_{best}"], alpha=0.2, label="P10-P90")
        ax.plot(g.delivery_datetime_utc, g[target], color="black", lw=1, label="Réel")
        ax.plot(g.delivery_datetime_utc, g[pred_col], lw=1, label=best)
        ax.plot(g.delivery_datetime_utc, g.pred_persistence_d1, lw=0.8, ls="--", alpha=0.7, label="persistance J-1")
        ax.set_title(a)
        ax.set_ylabel("EUR/MWh")
    axes[0, 0].legend(ncol=4, loc="upper left")
    fig.suptitle(f"Prix réel vs prévu ({n_days} derniers jours du test)")
    fig.tight_layout()
    return fig


def plot_scatter(t: pd.DataFrame, best: str, pred_col: str, target: str):
    areas = sorted(t.market_area.unique())
    fig, axes = plt.subplots(1, len(areas), figsize=(4.5 * len(areas), 4.5), squeeze=False)
    for ax, a in zip(axes[0], areas):
        g = t[t.market_area == a]
        ax.scatter(g[target], g[pred_col], s=3, alpha=0.3)
        lim = [min(g[target].min(), g[pred_col].min()), max(g[target].max(), g[pred_col].max())]
        ax.plot(lim, lim, "r--", lw=1)
        ax.set_title(a)
        ax.set_xlabel("Réel")
        ax.set_ylabel("Prévu")
    fig.suptitle(f"Réel vs prévu ({best}, test)")
    fig.tight_layout()
    return fig


def plot_error_overview(t: pd.DataFrame, pred_cols: dict[str, str], metrics_long: pd.DataFrame, target: str):
    """Distribution des erreurs, MAE par heure, MAE par zone, MAE par niveau de prix."""
    fig, axes = plt.subplots(2, 2, figsize=(16, 9))
    hour_mae = {m: (t[col] - t[target]).abs().groupby(t.hour_local).mean() for m, col in pred_cols.items()}
    bins = pd.cut(t[target], PRICE_BINS)
    for m, col in pred_cols.items():
        err = t[col] - t[target]
        axes[0, 0].hist(err.clip(-150, 150), bins=120, histtype="step", label=m, density=True)
        axes[0, 1].plot(hour_mae[m].index, hour_mae[m].values, marker=".", label=m)
        axes[1, 1].plot(err.abs().groupby(bins, observed=True).mean().to_numpy(), marker="o", label=m)
    axes[0, 0].set_title("Distribution des erreurs (prévu - réel, bornée à ±150)")
    axes[0, 0].legend(fontsize=8)
    axes[0, 1].set_title("MAE par heure locale")
    axes[0, 1].set_xlabel("heure")
    mae_area = (metrics_long.query("dataset == 'test' and segment_type == 'all' and metric == 'mae' and market_area != 'ALL'")
                .pivot(index="market_area", columns="model_name", values="value"))
    mae_area.plot.bar(ax=axes[1, 0], rot=0)
    axes[1, 0].set_title("MAE par zone (test)")
    labels = [str(c) for c in bins.cat.categories if (bins == c).any()]
    axes[1, 1].set_xticks(range(len(labels)))
    axes[1, 1].set_xticklabels(labels, rotation=30)
    axes[1, 1].set_title("MAE par niveau de prix réel")
    fig.tight_layout()
    return fig


def plot_representative_days(t: pd.DataFrame, best: str, pred_col: str, target: str):
    """Journées représentatives par zone : prix moyen max, prix min, volatilité max, jour de changement d'heure."""
    areas = sorted(t.market_area.unique())
    fig, axes = plt.subplots(len(areas), 4, figsize=(18, 3.2 * len(areas)), squeeze=False)
    for i, a in enumerate(areas):
        g = t[t.market_area == a].sort_values(KEYS)
        daily = g.groupby("delivery_date_local").agg(mean=(target, "mean"), mn=(target, "min"), sd=(target, "std"),
                                                    L=("day_length_h", "first"))
        picks = {"prix moyen max": daily["mean"].idxmax(), "prix min": daily["mn"].idxmin(),
                 "volatilité max": daily["sd"].idxmax(),
                 "jour DST": daily.index[daily.L != 24][0] if (daily.L != 24).any() else daily.index[0]}
        for j, (lab, d) in enumerate(picks.items()):
            gd, ax = g[g.delivery_date_local == d], axes[i, j]
            x = range(len(gd))
            ax.plot(x, gd[target], "k-", label="Réel")
            ax.plot(x, gd[pred_col], label=best)
            ax.plot(x, gd.pred_persistence_d1, "--", alpha=0.7, label="persist. J-1")
            ax.fill_between(x, gd[f"p10_{best}"], gd[f"p90_{best}"], alpha=0.2)
            ax.set_title(f"{a} {pd.Timestamp(d).date()} ({lab}, {len(gd)} h)", fontsize=9)
    axes[0, 0].legend(fontsize=8)
    fig.tight_layout()
    return fig


def evaluation_figures(t: pd.DataFrame, best: str, pred_cols: dict[str, str], metrics_long: pd.DataFrame,
                       target: str) -> dict:
    bcol = pred_cols[best]
    return {"timeseries_last21d": plot_timeseries(t, best, bcol, target),
            "scatter": plot_scatter(t, best, bcol, target),
            "errors_overview": plot_error_overview(t, pred_cols, metrics_long, target),
            "representative_days": plot_representative_days(t, best, bcol, target)}
