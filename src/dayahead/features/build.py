"""Feature engineering à partir de la grille horaire propre.

Règle anti-fuite : toute statistique sur le prix porte sur des jours de livraison locaux STRICTEMENT
antérieurs au jour D (fenêtres [D-a, D-1]). Les prévisions fondamentales du jour D sont autorisées :
elles sont publiées avant la fermeture du guichet (voir `features.registry` et `features.leakage`).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..config import KEYS
from ..ingestion.fuels import asof_fuel_features

CYCLIC = [("hour", "hour_local", 24, 0), ("dow", "dow", 7, 0), ("month", "month", 12, 1), ("doy", "doy", 365.25, 1)]
FUNDAMENTAL_DEV_COLS = ["load_fc_mw", "solar_fc_mw", "wind_fc_mw", "res_fc_mw", "residual_load_fc_mw"]


# ---------------------------------------------------------------------------------------------
# Fenêtres en jours de livraison (équivalent pandas de Window.rangeBetween(a, b) sur le numéro de jour)
# ---------------------------------------------------------------------------------------------
def _daily_aggregates(df: pd.DataFrame, col: str, group: list[str]) -> pd.DataFrame:
    """Agrégats par (groupe, jour) sur une grille de jours COMPLÈTE (jours absents = vides)."""
    x = df[col].astype(float)
    tmp = df[group + ["day_num"]].assign(_x=x, _x2=x ** 2, _neg=(x < 0).astype(float).where(x.notna()))
    agg = tmp.groupby(group + ["day_num"]).agg(sum=("_x", "sum"), count=("_x", "count"), sumsq=("_x2", "sum"),
                                               min=("_x", "min"), max=("_x", "max"), neg=("_neg", "sum"))
    days = np.arange(df["day_num"].min(), df["day_num"].max() + 1)
    groups = agg.index.droplevel("day_num").unique()
    tuples = [(*(g if isinstance(g, tuple) else (g,)), d) for g in groups for d in days]
    full = pd.MultiIndex.from_tuples(tuples, names=group + ["day_num"])
    agg = agg.reindex(full)
    agg[["sum", "count", "sumsq", "neg"]] = agg[["sum", "count", "sumsq", "neg"]].fillna(0.0)
    return agg


def _window(agg: pd.DataFrame, group: list[str], a: int, b: int, stats: tuple[str, ...]) -> pd.DataFrame:
    """Statistiques sur les jours [D+a, D+b] (a <= b <= 0), pour chaque (groupe, D)."""
    w = b - a + 1
    g = agg.groupby(level=group, sort=False)
    roll = lambda c, how: g[c].transform(lambda s: getattr(s.rolling(w, min_periods=1), how)().shift(-b))
    s, n = roll("sum", "sum"), roll("count", "sum")
    out = pd.DataFrame(index=agg.index)
    mean = (s / n).where(n > 0)
    if "mean" in stats:
        out["mean"] = mean
    if "std" in stats:
        var = (roll("sumsq", "sum") - s ** 2 / n) / (n - 1)
        out["std"] = np.sqrt(var.clip(lower=0)).where(n > 1)
    if "min" in stats:
        out["min"] = roll("min", "min")
    if "max" in stats:
        out["max"] = roll("max", "max")
    if "neg_share" in stats:
        out["neg_share"] = (roll("neg", "sum") / n).where(n > 0)
    return out


def _attach(df: pd.DataFrame, stats: pd.DataFrame, group: list[str], names: dict[str, str]) -> pd.DataFrame:
    right = stats[list(names)].rename(columns=names).reset_index()
    return df.merge(right, on=group + ["day_num"], how="left", validate="many_to_one")


# ---------------------------------------------------------------------------------------------
def add_calendar_features(df: pd.DataFrame, holidays: pd.DataFrame, peak_hours: tuple[int, int]) -> pd.DataFrame:
    df = df.copy()
    local, date = df["delivery_datetime_local"], df["delivery_date_local"]
    df["day_num"] = (date - pd.Timestamp("1970-01-01")).dt.days
    df["hour_local"] = local.dt.hour
    df["quarter_hour"] = local.dt.minute // 15
    df["dow"] = date.dt.dayofweek                        # 0 = lundi
    df["month"], df["year"], df["doy"] = date.dt.month, date.dt.year, date.dt.dayofyear
    df["is_weekend"] = (df["dow"] >= 5).astype(int)
    df["season"] = np.select([df.month.isin([12, 1, 2]), df.month.isin([3, 4, 5]), df.month.isin([6, 7, 8])], [0, 1, 2], 3)
    df["is_dst_change_day"] = (df["day_length_h"] != 24).astype(int)
    hol = holidays[["market_area", "delivery_date_local"]].drop_duplicates().assign(is_holiday=1)
    df = df.merge(hol, on=["market_area", "delivery_date_local"], how="left", validate="many_to_one")
    df["is_holiday"] = df["is_holiday"].fillna(0).astype(int)
    df["is_offday"] = ((df.is_weekend == 1) | (df.is_holiday == 1)).astype(int)
    lo, hi = peak_hours
    df["is_peak_hour"] = (df.hour_local.between(lo, hi) & (df.is_offday == 0)).astype(int)
    for name, col, period, shift in CYCLIC:
        ang = 2 * np.pi * (df[col] - shift) / period
        df[f"{name}_sin"], df[f"{name}_cos"] = np.sin(ang), np.cos(ang)
    return df


def add_price_history_features(df: pd.DataFrame, target: str, areas: list[str]) -> pd.DataFrame:
    """Prix retardés, statistiques glissantes, baselines et prix J-1 des zones voisines (jamais le jour D)."""
    hour_g, day_g = ["market_area", "hour_local"], ["market_area"]
    agg_h = _daily_aggregates(df, target, hour_g)
    for k in (1, 2, 7):
        df = _attach(df, _window(agg_h, hour_g, -k, -k, ("mean",)), hour_g, {"mean": f"price_lag_d{k}"})
    df = _attach(df, _window(agg_h, hour_g, -7, -1, ("mean",)), hour_g, {"mean": "price_samehour_mean_7d"})

    agg_d = _daily_aggregates(df, target, day_g)
    full = ("mean", "min", "max", "std", "neg_share")
    df = _attach(df, _window(agg_d, day_g, -1, -1, full), day_g,
                 {s: f"price_d1_{s}" for s in full})
    df = _attach(df, _window(agg_d, day_g, -7, -1, ("mean", "min", "max", "std")), day_g,
                 {"mean": "price_7d_mean", "min": "price_7d_min", "max": "price_7d_max", "std": "price_7d_std"})
    # Variable d'ÉVALUATION uniquement (volatilité réalisée du jour D) : jamais utilisée comme feature
    df = _attach(df, _window(agg_d, day_g, 0, 0, ("std",)), day_g, {"std": "eval_day_std_realized"})

    # Baseline 3 : moyenne historique (zone, jour de semaine, heure locale), fenêtre croissante jusqu'à D-1
    keys = ["market_area", "dow", "hour_local"]
    h = df.groupby(keys + ["day_num"])[target].agg(["sum", "count"]).reset_index().sort_values(keys + ["day_num"])
    cum = h.groupby(keys)[["sum", "count"]].cumsum() - h[["sum", "count"]]
    h["pred_hist_mean_dow_hour"] = (cum["sum"] / cum["count"]).where(cum["count"] > 0)
    df = df.merge(h[keys + ["day_num", "pred_hist_mean_dow_hour"]], on=keys + ["day_num"], how="left",
                  validate="many_to_one")

    # Prix J-1 des zones voisines, même heure UTC
    nb = df.pivot_table(index="delivery_datetime_utc", columns="market_area", values="price_lag_d1", aggfunc="first")
    nb = nb.reindex(columns=areas).add_prefix("nb_price_lag_d1_").reset_index()
    nb.columns.name = None
    df = df.merge(nb, on="delivery_datetime_utc", how="left", validate="many_to_one")
    df["pred_persistence_d1"] = df["price_lag_d1"]      # Baseline 1
    df["pred_persistence_d7"] = df["price_lag_d7"]      # Baseline 2
    return df


def add_fundamental_features(df: pd.DataFrame) -> pd.DataFrame:
    """Fondamentaux à partir des prévisions J-1 du jour D (publiées avant le guichet)."""
    on, off, sol, load = df["wind_onshore_fc_mw"], df["wind_offshore_fc_mw"], df["solar_fc_mw"], df["load_fc_mw"]
    df["wind_fc_mw"] = (on.fillna(0) + off.fillna(0)).where(on.notna() | off.notna())
    df["res_fc_mw"] = (df["wind_fc_mw"].fillna(0) + sol.fillna(0)).where(df["wind_fc_mw"].notna() | sol.notna())
    df["residual_load_fc_mw"] = load - df["res_fc_mw"]
    df["res_share_fc"] = df["res_fc_mw"] / load.where(load > 0)

    hour_g = ["market_area", "hour_local"]
    for c in FUNDAMENTAL_DEV_COLS:
        # écart à la « normale » glissante : moyenne de la même heure locale sur D-28..D-1 (aucune statistique globale)
        normal = _window(_daily_aggregates(df, c, hour_g), hour_g, -28, -1, ("mean",))
        df = _attach(df, normal, hour_g, {"mean": f"_{c}_normal"})
        df[f"{c}_dev28d"] = df[c] - df.pop(f"_{c}_normal")

    df = df.sort_values(KEYS).reset_index(drop=True)          # ordre UTC requis pour la rampe heure à heure
    rl = df["residual_load_fc_mw"]
    df["residual_load_fc_d1h"] = rl - rl.groupby(df["market_area"]).shift(1)
    day = df.groupby(["market_area", "day_num"])
    df["residual_load_fc_day_mean"] = day["residual_load_fc_mw"].transform("mean")
    df["residual_load_fc_day_max"] = day["residual_load_fc_mw"].transform("max")
    df["residual_load_fc_day_min"] = day["residual_load_fc_mw"].transform("min")
    df["res_share_fc_day_mean"] = day["res_share_fc"].transform("mean")
    df["rl_x_peak"] = rl * df["is_peak_hour"]
    df["res_share_x_offday"] = df["res_share_fc"] * df["is_offday"]
    return df


def add_fuel_features(df: pd.DataFrame, fuel_daily: pd.DataFrame | None, lag_days: int) -> pd.DataFrame:
    """Combustibles « as-of » : dernière clôture d'un jour de cotation <= D - lag_days, variations sur 7 jours,
    et interaction avec la part de consommation résiduelle (le gaz fixe le prix quand il est marginal)."""
    if fuel_daily is None or fuel_daily.empty:
        f = pd.DataFrame(index=pd.DatetimeIndex(df["delivery_date_local"].unique(), name="delivery_date_local"))
    else:
        f = asof_fuel_features(df["delivery_date_local"], fuel_daily, lag_days)
    out = pd.DataFrame(index=f.index)
    for src, name in [("ttf", "ttf_eur_mwh"), ("eua", "eua_eur_t"), ("srmc_ccgt", "srmc_ccgt_eur_mwh")]:
        cur, before = f.get(src), f.get(f"{src}_7d_before")
        out[name] = cur if cur is not None else np.nan
        out[name.split("_eur")[0] + "_chg_7d"] = (cur - before) if cur is not None and before is not None else np.nan
    df = df.merge(out.reset_index(), on="delivery_date_local", how="left", validate="many_to_one")
    rl_share = df["residual_load_fc_mw"] / df["load_fc_mw"].where(df["load_fc_mw"] > 0)
    df["srmc_x_rl_share"] = df["srmc_ccgt_eur_mwh"] * rl_share
    return df


def build_features(clean: pd.DataFrame, holidays: pd.DataFrame, config: dict,
                   fuel_daily: pd.DataFrame | None = None) -> pd.DataFrame:
    """Pipeline complet de features. Entrée : table horaire propre (`preparation.prepare_hourly`)
    et, si disponible, la table quotidienne des combustibles (`ingestion.fuels.fuel_daily_table`)."""
    for v in ("load", "solar", "wind_onshore", "wind_offshore"):
        if f"{v}_fc_mw" not in clean:
            clean = clean.assign(**{f"{v}_fc_mw": np.nan})        # variable absente : reste NULL, imputée plus tard
    df = add_calendar_features(clean, holidays, tuple(config["peak_hours_local"]))
    df = add_price_history_features(df, config["target_col"], list(config["market_areas"]))
    df = add_fundamental_features(df)
    df = add_fuel_features(df, fuel_daily, config.get("fuels", {}).get("lag_days", 2))
    return df.sort_values(KEYS).reset_index(drop=True)
