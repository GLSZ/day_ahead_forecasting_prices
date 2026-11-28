"""Découpage chronologique par date de livraison locale (mêmes bornes pour toutes les zones)
et validation croisée walk-forward à fenêtre croissante, à l'intérieur du train."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class Split:
    train_dates: np.ndarray
    val_dates: np.ndarray
    test_dates: np.ndarray
    cv_folds: list[tuple[np.ndarray, np.ndarray]]

    def table(self) -> pd.DataFrame:
        return pd.DataFrame([(name, d.min(), d.max(), len(d)) for name, d in
                             [("train", self.train_dates), ("val", self.val_dates), ("test", self.test_dates)]],
                            columns=["dataset", "first_date", "last_date", "n_days"])

    def folds_table(self) -> pd.DataFrame:
        return pd.DataFrame([(i + 1, tr[0], tr[-1], va[0], va[-1]) for i, (tr, va) in enumerate(self.cv_folds)],
                            columns=["fold", "train_start", "train_end", "valid_start", "valid_end"])


def model_frame(features: pd.DataFrame, config: dict, model_features: list[str]) -> pd.DataFrame:
    """Lignes modélisables : cible connue, après la période de chauffe des fenêtres glissantes."""
    warmup_end = pd.Timestamp(config["start_date"]) + pd.Timedelta(days=config["warmup_days"])
    df = features[features[config["target_col"]].notna() & (features.delivery_date_local >= warmup_end)].copy()
    df[model_features] = df[model_features].astype("float64")
    return df


def walk_forward_folds(dates: np.ndarray, n_folds: int) -> list[tuple[np.ndarray, np.ndarray]]:
    """Fenêtre croissante : le pli f s'entraîne sur les f premiers blocs et valide sur le bloc suivant."""
    block = len(dates) // (n_folds + 1)
    if block == 0:
        raise ValueError("Pas assez de dates d'entraînement pour la validation croisée walk-forward")
    return [(dates[: f * block], dates[f * block: (f + 1) * block]) for f in range(1, n_folds + 1)]


def chronological_split(df: pd.DataFrame, split: dict, n_folds: int) -> tuple[pd.DataFrame, Split]:
    """Ajoute la colonne `dataset` (train / val / test) et renvoie les bornes. Jamais de séparation aléatoire."""
    dates = np.array(sorted(df.delivery_date_local.unique()))
    n = len(dates)
    i_tr = int(round(n * split["train"]))
    i_va = int(round(n * (split["train"] + split["val"])))
    s = Split(dates[:i_tr], dates[i_tr:i_va], dates[i_va:], walk_forward_folds(dates[:i_tr], n_folds))
    df = df.copy()
    df["dataset"] = np.select([df.delivery_date_local.isin(s.train_dates), df.delivery_date_local.isin(s.val_dates)],
                              ["train", "val"], "test")
    assert_chronology(df, s)
    return df, s


def assert_chronology(df: pd.DataFrame, s: Split) -> None:
    """Chronologie stricte, aucun chevauchement, plis CV inclus dans le train."""
    if not (s.train_dates.max() < s.val_dates.min() and s.val_dates.max() < s.test_dates.min()):
        raise AssertionError("Chevauchement train/val/test")
    if not all(tr.max() < va.min() and va.max() <= s.train_dates.max() for tr, va in s.cv_folds):
        raise AssertionError("Plis CV invalides")
    for area, g in df.groupby("market_area"):
        if g.loc[g.dataset == "train", "delivery_date_local"].max() >= g.loc[g.dataset == "test", "delivery_date_local"].min():
            raise AssertionError(f"{area} : des dates de train sont postérieures au test")
