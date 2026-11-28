"""Orchestration : ingestion incrémentale -> qualité -> préparation -> features (dont combustibles) -> anti-fuite
-> découpage -> baselines + modèles statiques (linéaires, LightGBM) + réentraînement glissant -> évaluation
-> intervalles (statiques et conformes glissants) -> cohérence économique -> SHAP -> sorties -> tableau de bord.

Usage (depuis src/) :
    python -m dayahead.pipeline
    python -m dayahead.pipeline --areas FR --start 2025-01-01 --no-rolling
Puis : streamlit run ../app/dashboard.py
"""
from __future__ import annotations

import argparse
import hashlib
import logging
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from .config import KEYS, load_config
from .evaluation.economic_tests import run_economic_tests
from .evaluation.explain import shap_tables
from .evaluation.intervals import add_empirical_intervals, add_rolling_conformal_intervals, coverage_table, rolling_coverage
from .evaluation.metrics import add_eval_thresholds, comparison_table, evaluate, select_best_model
from .features.build import build_features
from .features.leakage import run_leakage_checks
from .features.registry import registry_for_config
from .ingestion.loader import RawInputs, load_inputs
from .modeling.split import Split, chronological_split, model_frame
from .modeling.training import FittedModel, fit_rolling, fit_static, linear_coefficients
from .preparation.calendar import holidays_table
from .preparation.clean import post_clean_checks, prepare_hourly
from .quality.checks import forecast_quality_summary, price_quality_summary
from .tracking.mlflow_tracking import log_step1_run
from .tracking.storage import predictions_table, save_outputs

log = logging.getLogger(__name__)

BASELINES = {"persistence_d1": "pred_persistence_d1", "persistence_d7": "pred_persistence_d7",
             "hist_mean_dow_hour": "pred_hist_mean_dow_hour"}


@dataclass
class RunResult:
    """Tous les objets intermédiaires d'une exécution, pour inspection dans un notebook ou des tests."""
    config: dict
    run_id: str
    inputs: RawInputs
    dq_summary: pd.DataFrame
    forecast_dq: pd.DataFrame
    clean: pd.DataFrame
    clean_checks: pd.DataFrame
    features: pd.DataFrame
    leakage: dict
    model_df: pd.DataFrame
    split: Split
    models: dict[tuple[str, str], FittedModel]
    rolling_models: dict[tuple[str, str], FittedModel]
    pred_cols: dict[str, str]
    eval_df: pd.DataFrame
    metrics_long: pd.DataFrame
    comparison: pd.DataFrame
    coverage: pd.DataFrame
    coverage_monthly: pd.DataFrame
    economic_tests: pd.DataFrame
    shap_importance: pd.DataFrame
    shap_sample: pd.DataFrame
    best_model: str
    val_scores: pd.Series
    data_version: str
    model_version: str
    baselines: dict = field(default_factory=lambda: dict(BASELINES))
    figures: dict = field(default_factory=dict)
    outputs: dict = field(default_factory=dict)
    mlflow_run_id: str | None = None

    @property
    def model_features(self) -> list[str]:
        return self.leakage["model_features"]

    def cv_results(self) -> pd.DataFrame:
        frames = [m.cv.assign(model_name=n, market_area=a) for (n, a), m in self.models.items() if not m.cv.empty]
        return pd.concat(frames, ignore_index=True).astype({c: str for c in ["model_name", "market_area"]}) if frames else pd.DataFrame()

    def model_info(self) -> pd.DataFrame:
        rows = [(n, a, m.spec.kind, m.spec.scope, m.anchor or "", str(m.params), len(m.features), m.n_train,
                 str(pd.Timestamp(m.final_fit_end).date()) if m.final_fit_end is not None else "", m.fit_seconds, self.model_version)
                for (n, a), m in {**self.models, **self.rolling_models}.items()]
        return pd.DataFrame(rows, columns=["model_name", "market_area", "kind", "scope", "anchor", "params", "n_features",
                                           "n_train", "final_fit_end", "fit_seconds", "model_version"])

    def report_tables(self) -> dict[str, pd.DataFrame]:
        linear_names = sorted({n for (n, _), m in self.models.items() if m.spec.is_linear})
        coefs = pd.concat([linear_coefficients(self.models, n).assign(model_name=n) for n in linear_names] or [pd.DataFrame()],
                          ignore_index=True)
        return {"dq_summary": self.dq_summary, "forecast_dq": self.forecast_dq, "leakage_report": self.leakage["report"],
                "split": self.split.table(), "economic_tests": self.economic_tests, "comparison": self.comparison,
                "coverage": self.coverage, "coverage_monthly": self.coverage_monthly, "linear_coefficients": coefs,
                "shap_importance": self.shap_importance, "shap_sample": self.shap_sample, "cv_results": self.cv_results(),
                "model_info": self.model_info(), "fuels_daily": self.inputs.fuels}


def run_pipeline(config: dict | None = None, refresh: bool = False, make_plots: bool = True, save: bool = True,
                 track: bool = True, rolling: bool | None = None) -> RunResult:
    config = config or load_config()
    T = config["target_col"]
    run_id = pd.Timestamp.now(tz="UTC").strftime("%Y%m%d_%H%M%S")
    log.info("Zones %s, %s -> %s", list(config["market_areas"]), config["start_date"], config["end_date"])

    # 1-2. Ingestion incrémentale et qualité
    inputs = load_inputs(config, refresh=refresh)
    dq_summary, forecast_dq = price_quality_summary(inputs.price, config), forecast_quality_summary(inputs.forecasts)

    # 3. Préparation
    clean = prepare_hourly(inputs.price, inputs.forecasts, config)
    clean_checks = post_clean_checks(clean, config)

    # 4-5. Features et contrôles anti-fuite
    holidays = holidays_table(list(config["market_areas"]), config["start_date"], config["end_date"])
    features = build_features(clean, holidays, config, inputs.fuels)
    registry = registry_for_config(config)
    missing = [f for f in registry if f not in features]
    if missing:
        raise AssertionError(f"Features déclarées mais non construites : {missing}")
    leakage = run_leakage_checks(clean, features, holidays, registry, config, inputs.fuels)
    log.info("Anti-fuite OK : %d features retenues, exclues : %s", len(leakage["model_features"]), leakage["excluded"])

    # 6. Découpage chronologique
    model_df, split = chronological_split(model_frame(features, config, leakage["model_features"]),
                                          config["split"], config["cv_n_folds"])

    # 7. Modèles statiques, puis réentraînement glissant mensuel
    model_df, models, static_cols = fit_static(model_df, split, leakage["model_features"], config)
    rolling_models, rolling_cols = {}, {}
    if config["rolling"].get("enabled") if rolling is None else rolling:
        model_df, rolling_models, rolling_cols = fit_rolling(model_df, split, config, models, config["rolling"]["models"])
    pred_cols = {**BASELINES, **static_cols, **rolling_cols}

    # 8. Évaluation sur un échantillon commun à tous les modèles ; sélection sur la validation
    model_df, _, _ = add_eval_thresholds(model_df, T)
    eval_df = model_df[model_df.dataset.isin(["val", "test"])]
    n_before = len(eval_df)
    eval_df = eval_df[eval_df[list(pred_cols.values())].notna().all(axis=1)].copy()
    log.info("Lignes d'évaluation communes : %d / %d", len(eval_df), n_before)
    metrics_long = pd.concat([evaluate(eval_df[eval_df.dataset == ds], pred_cols, ds, T) for ds in ["val", "test"]],
                             ignore_index=True)
    best, val_scores = select_best_model(metrics_long)
    log.info("MAE validation : %s -> modèle retenu : %s", val_scores.round(2).to_dict(), best)

    # 9. Intervalles : statiques (calibrés sur la validation) et conformes glissants (officiels)
    q = config["interval_quantiles"]
    eval_df = add_empirical_intervals(eval_df, pred_cols, T, q)
    eval_df = add_rolling_conformal_intervals(eval_df, pred_cols, T, q, **config["conformal"])
    coverage = coverage_table(eval_df, pred_cols, T)
    coverage_monthly = pd.concat([rolling_coverage(eval_df, m, T) for m in pred_cols], ignore_index=True)

    # 10. Cohérence économique et explicabilité
    economic = run_economic_tests(eval_df, model_df, clean, models, pred_cols, split.test_dates.min(), T)
    test_rows = eval_df[eval_df.dataset == "test"]
    shap_imp, shap_smp = shap_tables(models, test_rows, config["shap_sample"], config["seed"])

    data_version = hashlib.sha256(pd.util.hash_pandas_object(model_df[KEYS + [T]], index=False).to_numpy().tobytes()).hexdigest()[:16]
    result = RunResult(config, run_id, inputs, dq_summary, forecast_dq, clean, clean_checks, features, leakage, model_df,
                       split, models, rolling_models, pred_cols, eval_df, metrics_long, comparison_table(metrics_long),
                       coverage, coverage_monthly, economic, shap_imp, shap_smp, best, val_scores, data_version,
                       f"{config['code_version']}-{run_id}")

    # 11. Graphiques, sorties, MLflow
    if make_plots:
        from .reporting.plots import evaluation_figures
        result.figures = evaluation_figures(test_rows, best, pred_cols, metrics_long, T)
    if save:
        save_run(result)
    if track:
        result.mlflow_run_id = log_step1_run(result, config)
    return result


def save_run(result: RunResult) -> None:
    config, T = result.config, result.config["target_col"]
    preds = predictions_table(result.eval_df, result.pred_cols, T, result.model_version, config["horizon_days"])
    keep = KEYS + ["delivery_date_local", "delivery_datetime_local", "hour_local", T, "residual_load_fc_mw", "res_share_fc",
                   "load_fc_mw", "res_fc_mw", "srmc_ccgt_eur_mwh", "ttf_eur_mwh", "eua_eur_t", "is_negative_price"]
    tables = {"predictions": preds, "metrics": result.metrics_long.assign(model_version=result.model_version, run_utc=result.run_id),
              "features_light": result.features[[c for c in keep if c in result.features]],
              "clean_hourly": result.clean, "dq_monitoring": result.dq_summary,
              **{f"report_{k}": v for k, v in result.report_tables().items()}}
    result.outputs = save_outputs(tables, config, result.run_id)
    out_dir = Path(config["paths"]["output_dir"])
    (out_dir / result.run_id / "summary.txt").write_text(summary_text(result), encoding="utf-8")
    (out_dir / "LATEST").write_text(result.run_id, encoding="utf-8")
    if result.figures:
        fig_dir = out_dir / result.run_id / "figures"
        fig_dir.mkdir(parents=True, exist_ok=True)
        for name, fig in result.figures.items():
            fig.savefig(fig_dir / f"{name}.png", dpi=110, bbox_inches="tight")


# Compatibilité avec la première version
run_step1 = run_pipeline
Step1Result = RunResult


def summary_text(r: RunResult) -> str:
    """Résumé court : MAE / biais validation et test par modèle (toutes zones), couverture et tests."""
    m = r.metrics_long.query("market_area == 'ALL' and segment_type == 'all' and metric in ['mae', 'bias']")
    tab = m.pivot_table(index="model_name", columns=["metric", "dataset"], values="value")
    tab = tab.reindex(columns=[("mae", "val"), ("mae", "test"), ("bias", "test")]).sort_values(("mae", "val")).round(2)
    tab.columns = ["MAE val", "MAE test", "biais test"]
    cov = r.coverage.query("dataset == 'test' and market_area == 'ALL'").pivot(index="model_name", columns="method",
                                                                               values="coverage_p10_p90_pct")
    s = r.split
    lines = [f"Run {r.run_id} | zones {list(r.config['market_areas'])}",
             f"train {s.train_dates.min().date()} -> {s.train_dates.max().date()} | val {s.val_dates.min().date()} -> "
             f"{s.val_dates.max().date()} | test {s.test_dates.min().date()} -> {s.test_dates.max().date()}",
             f"Features retenues : {len(r.model_features)} | suspectes (|corr| > 0.95) : {r.leakage['suspects'] or 'aucune'}",
             "", "MAE et biais (EUR/MWh), toutes zones :", tab.to_string(), "",
             "Couverture P10-P90 sur le test (cible 80 %) :", cov.to_string(), "",
             f"Modèle retenu (validation) : {r.best_model}",
             f"Tests de cohérence : {r.economic_tests.status.value_counts().to_dict()}"]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Prévision des prix Day-Ahead européens")
    p.add_argument("--config", default=None, help="chemin du YAML (défaut : configs/step1.yaml)")
    p.add_argument("--areas", nargs="+", help="sous-ensemble de zones, ex. FR DE_LU")
    p.add_argument("--start", help="première date de livraison (AAAA-MM-JJ)")
    p.add_argument("--end", help="dernière date de livraison (AAAA-MM-JJ) ou auto")
    p.add_argument("--refresh", action="store_true", help="re-télécharger toute la période")
    p.add_argument("--no-rolling", action="store_true", help="désactiver le réentraînement glissant")
    p.add_argument("--no-plots", action="store_true")
    p.add_argument("--no-mlflow", action="store_true")
    a = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s - %(message)s")
    cfg = load_config(a.config, start_date=a.start, end_date=a.end, areas=a.areas)
    r = run_pipeline(cfg, refresh=a.refresh, make_plots=not a.no_plots, track=not a.no_mlflow,
                     rolling=False if a.no_rolling else None)
    print(summary_text(r))
    print(f"\nTableau de bord : streamlit run app/dashboard.py   (depuis la racine du projet)")


if __name__ == "__main__":
    main()
