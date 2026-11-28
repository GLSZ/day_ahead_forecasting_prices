"""Stockage brut incrémental : un fichier Parquet par série + la période déjà téléchargée (_coverage.json).

Une mise à jour ne télécharge que les dates absentes de la couverture, plus les `refresh_last_days` derniers
jours (révisions tardives). La couverture est mémorisée même quand une série est vide sur une période
(ex. éolien en mer avant sa mise en service), pour ne pas la redemander à chaque exécution.
"""
from __future__ import annotations

import json
import logging
from collections.abc import Callable
from pathlib import Path

import pandas as pd

log = logging.getLogger(__name__)

Fetcher = Callable[[str, str], pd.DataFrame]   # (start, end) dates incluses -> DataFrame


class RawStore:
    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self._cov_path = self.root / "_coverage.json"
        self.coverage: dict[str, list[str]] = json.loads(self._cov_path.read_text()) if self._cov_path.exists() else {}

    def path(self, series: str) -> Path:
        return self.root / f"{series}.parquet"

    def read(self, series: str) -> pd.DataFrame | None:
        p = self.path(series)
        return pd.read_parquet(p) if p.exists() else None

    def write(self, series: str, df: pd.DataFrame, start: str, end: str) -> None:
        df.to_parquet(self.path(series), index=False)
        self.coverage[series] = [start, end]
        self._cov_path.write_text(json.dumps(self.coverage, indent=1, sort_keys=True))

    def missing_ranges(self, series: str, start: str, end: str, refresh_last_days: int) -> list[tuple[str, str]]:
        """Plages [début, fin] à télécharger pour couvrir [start, end]."""
        s, e = pd.Timestamp(start), pd.Timestamp(end)
        if series not in self.coverage:
            return [(start, end)]
        cs, ce = (pd.Timestamp(x) for x in self.coverage[series])
        out = []
        if s < cs:
            out.append((s, min(e, cs - pd.Timedelta(days=1))))
        tail_start = max(s, ce - pd.Timedelta(days=refresh_last_days - 1)) if refresh_last_days > 0 else ce + pd.Timedelta(days=1)
        if e >= tail_start:
            out.append((tail_start, e))
        return [(a.strftime("%Y-%m-%d"), b.strftime("%Y-%m-%d")) for a, b in out if a <= b]

    def update(self, series: str, fetch: Fetcher, start: str, end: str, key_cols: list[str],
               refresh_last_days: int = 3) -> pd.DataFrame:
        """Complète la série sur [start, end] puis renvoie toute la série stockée."""
        old = self.read(series)
        ranges = self.missing_ranges(series, start, end, refresh_last_days)
        new = [f for a, b in ranges if not (f := fetch(a, b)).empty]
        if ranges:
            log.info("%-28s téléchargement %s", series, ", ".join(f"{a}..{b}" for a, b in ranges))
        frames = [x for x in [old, *new] if x is not None and not x.empty]
        df = (pd.concat(frames, ignore_index=True).drop_duplicates(key_cols, keep="last")
              .sort_values(key_cols).reset_index(drop=True)) if frames else (old if old is not None else pd.DataFrame())
        if ranges or old is None:
            cov = self.coverage.get(series, [start, end])
            self.write(series, df, min(start, cov[0]), max(end, cov[1]))
        return df
