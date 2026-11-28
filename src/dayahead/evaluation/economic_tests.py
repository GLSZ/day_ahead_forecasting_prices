"""Tests de cohérence économique (sur le TEST). Ils repèrent des incohérences manifestes sans imposer de linéarité.

Statuts : PASS, WARN (à surveiller), FAIL (incohérent), N/A (non applicable).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..config import KEYS
from ..modeling.training import GLOBAL, FittedModel

RL_COLS = ["residual_load_fc_mw", "residual_load_fc_mw_dev28d", "residual_load_fc_day_mean",
           "residual_load_fc_day_max", "residual_load_fc_day_min"]


def shock(X: pd.DataFrame, kind: str, delta: float) -> pd.DataFrame:
    """Choc « toutes choses égales par ailleurs », propagé de façon cohérente aux features dérivées :
    load = +delta MW de consommation prévue ; res = +delta MW d'éolien prévu ; gas = +10 EUR/MWh sur le TTF."""
    X = X.copy()

    def add(cols, d):
        for c in cols:
            if c in X:
                X[c] = X[c] + d

    if kind == "gas":
        # hausse récente du gaz (dans les 7 derniers jours) : le niveau ET la variation sur 7 jours augmentent ;
        # l'ancre de prix (moyenne des 7 derniers jours) n'a pas encore intégré la hausse
        add(["ttf_eur_mwh", "ttf_chg_7d"], delta)
        add(["srmc_ccgt_eur_mwh", "srmc_ccgt_chg_7d"], delta / 0.5)
        if "srmc_ccgt_eur_mwh" in X:
            if "srmc_x_rl_share" in X:
                X["srmc_x_rl_share"] = X["srmc_ccgt_eur_mwh"] * X["residual_load_fc_mw"] / X["load_fc_mw"]
        return X
    if kind == "load":
        add(["load_fc_mw", "load_fc_mw_dev28d"] + RL_COLS, delta)
        sign_rl = 1
    else:
        add(["wind_onshore_fc_mw", "wind_fc_mw", "res_fc_mw", "wind_fc_mw_dev28d", "res_fc_mw_dev28d"], delta)
        add(RL_COLS, -delta)
        sign_rl = -1
    if "rl_x_peak" in X:
        X["rl_x_peak"] = X["rl_x_peak"] + sign_rl * delta * X["is_peak_hour"]
    if "res_share_fc" in X and "res_fc_mw" in X and "load_fc_mw" in X:
        X["res_share_fc"] = X["res_fc_mw"] / X["load_fc_mw"]
        if "res_share_x_offday" in X:
            X["res_share_x_offday"] = X["res_share_fc"] * X["is_offday"]
    if "srmc_x_rl_share" in X:
        X["srmc_x_rl_share"] = X["srmc_ccgt_eur_mwh"] * X["residual_load_fc_mw"] / X["load_fc_mw"]
    return X


def _status(ok: bool, warn: bool = False) -> str:
    return "PASS" if ok else ("WARN" if warn else "FAIL")


SHOCKS = [("load", 1, "hausse de 10 % de la conso. prévue -> prix en hausse"),
          ("res", -1, "éolien +10 % de la conso. -> prix en baisse"),
          ("gas", 1, "TTF +10 EUR/MWh -> prix en hausse")]


def run_economic_tests(eval_df: pd.DataFrame, model_df: pd.DataFrame, clean: pd.DataFrame,
                       models: dict[tuple[str, str], FittedModel], pred_cols: dict[str, str], test_start,
                       target: str) -> pd.DataFrame:
    """Contrôles : clés alignées, entraînement antérieur au test, imputation ajustée sur le train,
    prix négatifs possibles, prévisions non constantes, pics non ignorés, réponse aux chocs fondamentaux
    (modèles statiques ; les modèles glissants sont ré-estimés chaque mois)."""
    tests = []
    t = eval_df[eval_df.dataset == "test"]
    chk = t[KEYS + [target]].merge(clean[KEYS + [target]], on=KEYS, suffixes=("", "_clean"), validate="one_to_one")
    n_dup = int(t.duplicated(KEYS).sum())
    tests.append(("ALL", "all", "clés uniques et alignées (zone, heure UTC)",
                  _status(n_dup == 0 and len(chk) == len(t) and np.allclose(chk[target], chk[f"{target}_clean"])),
                  f"{len(t)} lignes, {n_dup} doublons"))

    for (m, a), info in models.items():
        tests.append((a, m, "entraînement antérieur au test", _status(info.final_fit_end < pd.Timestamp(test_start)),
                      f"fin d'ajustement {info.final_fit_end.date()} < début du test {pd.Timestamp(test_start).date()}"))
        if info.spec.is_linear:
            imp = info.est_train.named_steps["pre"].named_transformers_["num"].named_steps["imp"]
            trn = model_df[(model_df.market_area == a) & (model_df.dataset == "train")]
            y = trn[target] - trn[info.anchor] if info.anchor else trn[target]
            med = trn.loc[y.notna(), info.features].median().to_numpy()
            tests.append((a, m, "imputation/normalisation ajustées sur le train",
                          _status(np.allclose(imp.statistics_, med, equal_nan=True)), "médianes = médianes du train"))

    for m, col in pred_cols.items():
        for a, g in t.groupby("market_area"):
            y, p = g[target].to_numpy(), g[col].to_numpy()
            n_neg_obs, n_neg_pred = int((y < 0).sum()), int((p < 0).sum())
            tests.append((a, m, "capacité à prévoir des prix négatifs", "N/A" if n_neg_obs == 0 else _status(n_neg_pred > 0),
                          f"{n_neg_obs} négatifs observés, {n_neg_pred} prévus"))
            ratio = p.std() / y.std()
            tests.append((a, m, "prévisions non constantes (écart-type prévu / réel)", _status(ratio > 0.2, ratio > 0.05),
                          f"ratio = {ratio:.2f}"))
            top = y >= np.quantile(y, 0.95)
            resp = (p[top].mean() - p.mean()) / (y[top].mean() - y.mean())
            tests.append((a, m, "pics non ignorés (réponse sur le top 5 %)", _status(resp >= 0.3, resp >= 0.1), f"réponse = {resp:.2f}"))
            info = models.get((m, a)) or models.get((m, GLOBAL))
            if info is None:
                continue
            base = info.predict(g)
            for kind, expected, label in SHOCKS:
                if kind == "gas" and "ttf_eur_mwh" not in info.features:
                    continue
                delta = 10.0 if kind == "gas" else 0.10 * g["load_fc_mw"].mean()
                d = info.predict(shock(g, kind, delta)) - base
                share = float((np.sign(d) == expected).mean())
                tests.append((a, m, label, _status(np.sign(d.mean()) == expected and share >= 0.6, np.sign(d.mean()) == expected),
                              f"effet moyen {d.mean():+.2f} EUR/MWh, bon sens pour {100 * share:.0f} % des heures"))
    return pd.DataFrame(tests, columns=["market_area", "model_name", "test", "status", "detail"])
