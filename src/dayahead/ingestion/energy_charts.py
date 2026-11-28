"""Client de l'API publique Energy-Charts (Fraunhofer ISE).

Données sous licence CC BY 4.0 : citer « Energy-Charts / Fraunhofer ISE » (et la source d'origine indiquée dans
`license_info`, ex. Bundesnetzagentur | SMARD.de) lors de toute diffusion.

L'API limite le débit (HTTP 429) : les requêtes sont séquentielles, espacées de `pause_s`, et l'en-tête
Retry-After est respecté. Une réponse 404 signifie « série absente sur cette période » (ex. éolien en mer
avant sa mise en service) : elle n'est pas re-découpée.
"""
from __future__ import annotations

import logging
import time
from collections.abc import Iterator

import pandas as pd
import requests

log = logging.getLogger(__name__)

BASE_URL = "https://api.energy-charts.info"
RETRY_STATUS = {429, 500, 502, 503, 504}


class EnergyChartsClient:
    def __init__(self, base_url: str = BASE_URL, max_retries: int = 8, pause_s: float = 1.0,
                 timeout_s: int = 120, session: requests.Session | None = None):
        self.base_url, self.max_retries, self.pause_s, self.timeout_s = base_url, max_retries, pause_s, timeout_s
        self.session = session or requests.Session()
        self.n_requests = 0

    def get_json(self, path: str, params: dict) -> dict | None:
        """GET JSON avec reprise sur 429/5xx. Renvoie None si la série n'existe pas (autres codes 4xx)."""
        url, last_err = f"{self.base_url}/{path}", None
        for attempt in range(self.max_retries):
            try:
                r = self.session.get(url, params=params, timeout=self.timeout_s)
                self.n_requests += 1
            except requests.RequestException as e:
                last_err = repr(e)
                time.sleep(min(60, 2 ** attempt))
                continue
            time.sleep(self.pause_s)
            if r.status_code == 200:
                return r.json()
            last_err = f"HTTP {r.status_code} {r.text[:150]}"
            if r.status_code in RETRY_STATUS:
                retry_after = r.headers.get("Retry-After")
                wait = float(retry_after) if retry_after and retry_after.isdigit() else min(60, 5 * 2 ** attempt)
                log.debug("%s -> attente %.0f s", last_err, wait)
                time.sleep(wait)
                continue
            return None
        raise RuntimeError(f"Échec définitif {url} {params} : {last_err}")

    def fetch_chunk(self, kind: str, area_cfg: dict, start: str, end: str) -> pd.DataFrame | None:
        """Un bloc [start, end]. None = série absente (404) ; DataFrame vide = réponse sans données."""
        if kind == "price":
            js = self.get_json("price", {"bzn": area_cfg["bzn"], "start": start, "end": end})
            return None if js is None else json_to_frame(js, "price")
        js = self.get_json("public_power_forecast", {"country": area_cfg["country"], "production_type": kind,
                                                     "forecast_type": "day-ahead", "start": start, "end": end})
        return None if js is None else json_to_frame(js, "forecast_values")


def date_chunks(start: str, end: str, months: int) -> Iterator[tuple[str, str]]:
    """Découpe [start, end] (dates incluses) en blocs de `months` mois."""
    s, e = pd.Timestamp(start), pd.Timestamp(end)
    while s <= e:
        nxt = min(s + pd.DateOffset(months=months) - pd.Timedelta(days=1), e)
        yield s.strftime("%Y-%m-%d"), nxt.strftime("%Y-%m-%d")
        s = nxt + pd.Timedelta(days=1)


def empty_frame() -> pd.DataFrame:
    return pd.DataFrame({"delivery_datetime_utc": pd.Series(dtype="datetime64[ns, UTC]"), "value": pd.Series(dtype="float64")})


def json_to_frame(js: dict | None, value_key: str) -> pd.DataFrame:
    """Réponse API -> DataFrame (delivery_datetime_utc tz-aware UTC = début de période, value)."""
    if not js or not js.get("unix_seconds"):
        return empty_frame()
    ts = js["unix_seconds"]
    vals = list(js.get(value_key) or [])[: len(ts)]
    vals += [None] * (len(ts) - len(vals))
    return pd.DataFrame({"delivery_datetime_utc": pd.to_datetime(ts, unit="s", utc=True),
                         "value": pd.to_numeric(pd.Series(vals, dtype="object"), errors="coerce")})


def fetch_range(client: EnergyChartsClient, kind: str, area_cfg: dict, start: str, end: str,
                months: int = 12) -> pd.DataFrame:
    """Télécharge [start, end] par blocs ; re-découpe en mois uniquement un bloc qui revient VIDE (pas un 404)."""
    frames = []
    for s, e in date_chunks(start, end, months):
        f = client.fetch_chunk(kind, area_cfg, s, e)
        if f is not None and f.empty and months > 1:
            parts = [client.fetch_chunk(kind, area_cfg, s2, e2) for s2, e2 in date_chunks(s, e, 1)]
            f = pd.concat([p for p in parts if p is not None] or [empty_frame()], ignore_index=True)
        if f is not None and not f.empty:
            frames.append(f)
    return pd.concat(frames, ignore_index=True) if frames else empty_frame()
