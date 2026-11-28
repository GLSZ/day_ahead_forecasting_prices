"""Stockage des sorties : Parquet local par exécution, et tables Delta si une session Spark est disponible
et que `delta_output.catalog` / `delta_output.schema` sont renseignés."""
from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

log = logging.getLogger(__name__)

# Tables historisées (append) ; les autres sont réécrites à chaque exécution
APPEND_TABLES = {"predictions", "metrics", "model_info", "dq_monitoring"}
PRED_KEY = ["market_area", "delivery_datetime_utc", "time_step", "forecast_creation_datetime_utc", "model_name", "model_version"]


def get_spark():
    """Session Spark active (Databricks) ou None en local."""
    try:
        from pyspark.sql import SparkSession
    except ImportError:
        return None
    return SparkSession.getActiveSession()


def predictions_table(eval_df: pd.DataFrame, pred_cols: dict[str, str], target: str, model_version: str,
                      horizon_days: int) -> pd.DataFrame:
    """Prévisions au schéma cible (une ligne par zone x heure x modèle), clé unique vérifiée."""
    frames = []
    for m, col in pred_cols.items():
        f = eval_df[["market_area", "delivery_datetime_utc", "delivery_datetime_local_iso", "forecast_creation_datetime_utc",
                     "time_step", "source_time_step_min", "dataset", target, col, f"p10_{m}", f"p50_{m}", f"p90_{m}"]].copy()
        f.columns = ["market_area", "delivery_datetime_utc", "delivery_datetime_local", "forecast_creation_datetime_utc",
                     "time_step", "source_time_step_min", "dataset", "actual_price_eur_mwh", "predicted_price_eur_mwh",
                     "prediction_p10", "prediction_p50", "prediction_p90"]
        f["model_name"], f["model_version"], f["horizon_days"] = m, model_version, horizon_days
        frames.append(f)
    out = pd.concat(frames, ignore_index=True)
    if out.duplicated(PRED_KEY).any():
        raise AssertionError("Clé de prévision non unique")
    return out


def save_outputs(outputs: dict[str, pd.DataFrame], config: dict, run_id: str) -> dict[str, str]:
    """Écrit chaque table en Parquet dans outputs/<run_id>/, puis en Delta si configuré. Renvoie les emplacements."""
    out_dir = Path(config["paths"]["output_dir"]) / run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    delta, spark = config.get("delta_output", {}), get_spark()
    locations = {}
    for name, pdf in outputs.items():
        pdf = pdf.copy()
        pdf.attrs = {}
        path = out_dir / f"{name}.parquet"
        pdf.to_parquet(path, index=False)
        locations[name] = str(path)
        if spark is not None and delta.get("catalog") and delta.get("schema"):
            fq = f"`{delta['catalog']}`.`{delta['schema']}`.{delta.get('table_prefix', 'dap_')}{name}"
            (spark.createDataFrame(pdf).write.format("delta").mode("append" if name in APPEND_TABLES else "overwrite")
             .option("mergeSchema", "true").saveAsTable(fq))
            locations[name] += f" ; {fq}"
        log.info("%-15s %9d lignes -> %s", name, len(pdf), locations[name])
    return locations
