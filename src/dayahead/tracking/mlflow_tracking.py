"""Suivi MLflow : un run parent (contexte, qualité, anti-fuite, graphiques) + un run enfant par modèle.

Optionnel : si mlflow n'est pas installé ou si `mlflow.enabled` est faux, rien n'est enregistré.
"""
from __future__ import annotations

import json
import logging

import pandas as pd

log = logging.getLogger(__name__)

REPORT_METRICS = ["mae", "rmse", "medae", "bias", "wape", "smape", "r2", "corr", "p90_abs_err", "max_abs_err",
                  "sign_accuracy", "neg_recall", "high_recall", "peak_mae"]


def mlflow_available(config: dict) -> bool:
    if not config.get("mlflow", {}).get("enabled"):
        return False
    try:
        import mlflow  # noqa: F401
        return True
    except ImportError:
        log.warning("mlflow n'est pas installé : suivi MLflow ignoré (pip install mlflow pour l'activer)")
        return False


def log_step1_run(result, config: dict) -> str | None:
    """Enregistre une exécution complète de l'étape 1. `result` est un `Step1Result`. Renvoie l'id du run parent."""
    if not mlflow_available(config):
        return None
    import mlflow
    from mlflow.models import infer_signature

    from ..modeling.estimators import design_matrix

    cfg = config["mlflow"]
    if cfg.get("tracking_uri"):
        mlflow.set_tracking_uri(cfg["tracking_uri"])
    mlflow.set_experiment(cfg["experiment"])
    s = result.split
    period = lambda d: f"{pd.Timestamp(d.min()).date()} -> {pd.Timestamp(d.max()).date()}"
    target = config["target_col"]

    with mlflow.start_run(run_name=f"step1_{result.run_id}") as parent:
        mlflow.set_tags({"project": config["project_name"], "stage": "step1", "code_version": config["code_version"],
                         "model_version": result.model_version, "data_version": result.data_version,
                         "source_mode": config["source_mode"]})
        mlflow.log_params({"market_areas": ",".join(config["market_areas"]), "target": target,
                           "freq_min": config["model_freq_min"], "horizon_days": config["horizon_days"],
                           "train_period": period(s.train_dates), "val_period": period(s.val_dates),
                           "test_period": period(s.test_dates), "n_features": len(result.model_features),
                           "seed": config["seed"], "strict_availability": config["strict_availability"],
                           "selected_model": result.best_model})
        mlflow.log_dict(json.loads(json.dumps(config, default=str)), "config.json")
        mlflow.log_text("\n".join(result.model_features), "features.txt")
        for name, df in result.report_tables().items():
            mlflow.log_text(df.to_csv(index=False), f"reports/{name}.csv")
        for name, fig in result.figures.items():
            mlflow.log_figure(fig, f"plots/{name}.png")

        for m in result.pred_cols:
            with mlflow.start_run(run_name=m, nested=True):
                mlflow.set_tags({"model_name": m, "model_version": result.model_version,
                                 "family": "baseline" if m in result.baselines else "model"})
                ml = result.metrics_long[result.metrics_long.model_name == m]
                agg = ml[(ml.segment_type == "all") & ml.metric.isin(REPORT_METRICS)]
                mlflow.log_metrics({f"{r.dataset}_{r.metric}" + ("" if r.market_area == "ALL" else f"_{r.market_area}"): r.value
                                    for r in agg.itertuples() if pd.notna(r.value)})
                mlflow.log_text(ml.to_csv(index=False), "metrics_long.csv")
                for (name, area), info in {**result.models, **result.rolling_models}.items():
                    if name != m:
                        continue
                    mlflow.log_params({f"{area}_{k}": v for k, v in info.params.items()}
                                      | {f"{area}_n_train": info.n_train, f"{area}_fit_seconds": info.fit_seconds,
                                         # modèle « delta » : le pipeline prédit (prix - ancre), ajouter l'ancre
                                         f"{area}_target_anchor": info.anchor or "none"})
                    mlflow.log_text(info.cv.to_csv(index=False), f"cv/{area}_cv_results.csv")
                    trn = result.model_df[result.model_df.dataset == "train"]
                    trn = trn if area == "ALL" else trn[trn.market_area == area]
                    X = design_matrix(trn.head(200), info.features, info.spec, info.areas)
                    sig = infer_signature(X, info.est_final.predict(X))
                    try:                                    # MLflow >= 3
                        mlflow.sklearn.log_model(info.est_final, name=f"model_{area}", signature=sig)
                    except TypeError:                       # MLflow 2.x
                        mlflow.sklearn.log_model(info.est_final, artifact_path=f"model_{area}", signature=sig)
        log.info("Run parent MLflow : %s", parent.info.run_id)
        return parent.info.run_id
