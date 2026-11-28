import numpy as np
import pandas as pd
import pytest

from dayahead.evaluation.intervals import add_rolling_conformal_intervals
from dayahead.evaluation.metrics import compute_metrics
from dayahead.modeling.split import Split, chronological_split, walk_forward_folds
from dayahead.modeling.training import refit_dates
from dayahead.pipeline import run_pipeline, summary_text

T = "day_ahead_price_eur_mwh"


def test_metrics_known_case():
    t = pd.DataFrame({T: [10.0, -5.0, 100.0], "p": [12.0, -1.0, 90.0], "high_thr": [50.0] * 3, "is_peak_hour": [1, 0, 1]})
    m = compute_metrics(t, "p", T)
    assert m["mae"] == pytest.approx(16 / 3)
    assert m["bias"] == pytest.approx((2 + 4 - 10) / 3)
    assert m["neg_recall"] == 1.0 and m["peak_mae"] == pytest.approx(6)
    assert m["sign_accuracy"] == 1.0


def test_split_is_chronological():
    dates = pd.date_range("2024-01-01", periods=100, freq="D")
    df = pd.DataFrame({"market_area": "FR", "delivery_date_local": np.repeat(dates, 2)})
    out, s = chronological_split(df, {"train": 0.7, "val": 0.15, "test": 0.15}, 3)
    assert s.train_dates.max() < s.val_dates.min() < s.test_dates.min()
    assert len(s.test_dates) == 15
    for tr, va in walk_forward_folds(s.train_dates, 3):
        assert tr.max() < va.min()


def test_refit_dates_monthly():
    d = lambda a, b: pd.date_range(a, b, freq="D").to_numpy()
    s = Split(d("2024-01-01", "2024-09-30"), d("2024-10-04", "2024-12-31"), d("2025-01-01", "2025-02-15"), [])
    assert refit_dates(s) == [pd.Timestamp("2024-10-04"), pd.Timestamp("2024-11-01"), pd.Timestamp("2024-12-01"),
                              pd.Timestamp("2025-01-01"), pd.Timestamp("2025-02-01")]


def test_conformal_uses_only_past_residuals():
    days = pd.date_range("2025-01-01", periods=40, freq="D")
    df = pd.DataFrame({"market_area": "FR", "delivery_date_local": np.repeat(days, 24), T: 0.0, "p": 0.0})
    df.loc[df.delivery_date_local.isin(days[28:31]), T] = 1000.0     # choc sur 3 jours (21 % de la fenêtre)
    out = add_rolling_conformal_intervals(df, {"m": "p"}, T, [0.1, 0.5, 0.9], window_days=14, min_obs=48)
    day = lambda i: out[out.delivery_date_local == days[i]]
    assert day(1).p90_m.isna().all()                                 # historique insuffisant
    assert (day(28).p90_m == 0).all()                                # le choc du jour même n'est pas utilisé
    assert (day(31).p90_m > 0).all()                                 # il l'est une fois connu


def test_pipeline_end_to_end(inputs, config, monkeypatch):
    """Exécution complète sur données synthétiques, sans réseau ni MLflow."""
    monkeypatch.setattr("dayahead.pipeline.load_inputs", lambda cfg, refresh=False: inputs)
    r = run_pipeline(config, make_plots=True, save=True, track=False)
    expected = {"persistence_d1", "persistence_d7", "hist_mean_dow_hour", "ridge", "elasticnet", "ridge_delta",
                "lgbm_zone", "lgbm_global", "ridge_roll", "lgbm_global_roll"}
    assert set(r.pred_cols) == expected
    assert set(r.comparison.model_name) == expected
    assert r.best_model in expected
    assert not r.leakage["excluded"]
    assert {"ttf_eur_mwh", "srmc_ccgt_eur_mwh"} <= set(r.model_features)
    assert ("lgbm_global", "ALL") in r.models and ("lgbm_zone", "FR") in r.models
    # le réentraînement glissant n'utilise que des dates antérieures au mois prévu
    for (name, _), m in r.rolling_models.items():
        assert m.final_fit_end < pd.Timestamp(r.split.test_dates.max()).to_period("M").to_timestamp()
    assert not r.shap_importance.empty and set(r.shap_importance.model_name) == {"lgbm_zone", "lgbm_global"}
    assert {"statique", "conforme glissant"} == set(r.coverage.method)
    assert any("TTF" in t for t in r.economic_tests.test)
    preds = pd.read_parquet(r.outputs["predictions"].split(" ; ")[0])
    assert {"prediction_p10", "prediction_p50", "prediction_p90", "model_version"} <= set(preds.columns)
    assert "MAE" in summary_text(r)
    mae = r.metrics_long.query("dataset == 'val' and market_area == 'ALL' and segment_type == 'all' and metric == 'mae'")
    mae = mae.set_index("model_name")["value"]
    assert mae["ridge"] < mae["persistence_d1"]
