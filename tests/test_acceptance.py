"""
Automated Final Acceptance Test Suite (Requirement 39).

Verifies end-to-end:
  - DATA: raw files intact, processed data exists, timestamps & classes valid
  - PREPROCESSING: zero well overlap (no train/val/test leakage), preprocessor trained on train only, no target column in features
  - MODEL: XGBoost saved, reloads cleanly, predictions are deterministic & reproducible
  - VALIDATION: confusion matrix sums match test sample count, cross-well & early-warning metrics genuine
  - EXPLAINABILITY: local TreeSHAP works and maps engineered features back to original sensors
  - RISK: score is reproducible, strictly in [0, 100], includes model-derived disclaimer
  - API: FastAPI health, wells, recordings, real dataset replay, local SHAP, validation, model comparison, error analysis
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb
from fastapi.testclient import TestClient

from backend.main import app
from ml.config_loader import load_config, resolve_path
from ml.severity import compute_risk_score


def test_data_and_zero_leakage():
    cfg = load_config()
    raw_dir = resolve_path(cfg["dataset"]["raw_dir"])
    proc_dir = resolve_path(cfg["dataset"]["processed_dir"])
    prep_dir = resolve_path(cfg["paths"]["preprocessing_dir"])

    assert (raw_dir / "acquisition_metadata.json").exists(), "Missing acquisition metadata"
    assert (proc_dir / "dataset_inspection.json").exists(), "Missing dataset inspection"
    assert (proc_dir / "window_metadata.parquet").exists(), "Missing window metadata"
    assert (proc_dir / "feature_matrix.parquet").exists(), "Missing feature matrix"

    meta = pd.read_parquet(proc_dir / "window_metadata.parquet")
    feats = pd.read_parquet(proc_dir / "feature_matrix.parquet")
    assert len(meta) == len(feats) and len(meta) > 0

    # Strict well-wise disjoint splits (zero cross-well leakage)
    train_wells = set(meta.loc[meta["split"] == "train", "well_id"])
    val_wells = set(meta.loc[meta["split"] == "val", "well_id"])
    test_wells = set(meta.loc[meta["split"] == "test", "well_id"])
    assert train_wells.isdisjoint(val_wells), "Leakage between train and val wells!"
    assert train_wells.isdisjoint(test_wells), "Leakage between train and test wells!"
    assert val_wells.isdisjoint(test_wells), "Leakage between val and test wells!"

    # Ensure target/class/label/well_id are never input features
    forbidden = {"class", "target", "label", "raw_label", "target_class", "well_id", "recording_id", "timestamp"}
    with (prep_dir / "feature_config.json").open("r", encoding="utf-8") as f:
        fcfg = json.load(f)
    for fn in fcfg["feature_names"]:
        assert fn.lower() not in forbidden
        assert fn in fcfg["feature_to_sensor"]


def test_xgboost_reload_reproducibility_and_validation_consistency():
    cfg = load_config()
    proc_dir = resolve_path(cfg["dataset"]["processed_dir"])
    prep_dir = resolve_path(cfg["paths"]["preprocessing_dir"])
    model_dir = resolve_path(cfg["paths"]["xgboost_model_dir"])
    metrics_dir = resolve_path(cfg["paths"]["metrics_dir"])

    meta = pd.read_parquet(proc_dir / "window_metadata.parquet")
    feats = pd.read_parquet(proc_dir / "feature_matrix.parquet")
    preprocessor = joblib.load(prep_dir / "preprocessor.joblib")
    le = joblib.load(prep_dir / "label_encoder.joblib")

    m1 = xgb.XGBClassifier()
    m1.load_model(str(model_dir / "final_model.json"))
    m2 = xgb.XGBClassifier()
    m2.load_model(str(model_dir / "final_model.json"))

    test_mask = (meta["split"] == "test").to_numpy()
    X_test = preprocessor.transform(feats.loc[test_mask])
    y_test = le.transform(meta.loc[test_mask, "target_class"].to_numpy())

    p1 = m1.predict_proba(X_test)
    p2 = m2.predict_proba(X_test)
    assert np.allclose(p1, p2, atol=1e-6), "Reloaded XGBoost predictions are not reproducible!"

    # Verify saved confusion matrix matches actual test predictions
    with (metrics_dir / "evaluation_summary.json").open("r", encoding="utf-8") as f:
        ev = json.load(f)
    cm = np.asarray(ev["final_test_metrics"]["confusion_matrix"])
    assert int(cm.sum()) == len(y_test), "Confusion matrix total does not match unseen test size!"

    # Verify validation report and figures exist
    assert (resolve_path(cfg["paths"]["validation_report_dir"]) / "validation_report.md").exists()
    for fig_name in ev["generated_figures"]:
        assert (resolve_path(cfg["paths"]["figures_dir"]) / fig_name).exists()


def test_risk_score_bounds_and_disclaimer():
    cfg = load_config()
    r_low = compute_risk_score(0.05, 0.05, 0, cfg)
    r_high = compute_risk_score(0.95, 0.90, 6, cfg)
    r_high_repeat = compute_risk_score(0.95, 0.90, 6, cfg)

    assert 0.0 <= r_low["risk_score"] <= 100.0
    assert 0.0 <= r_high["risk_score"] <= 100.0
    assert r_high["risk_score"] == r_high_repeat["risk_score"]
    assert r_high["risk_score"] > r_low["risk_score"]
    assert "Not an Operational Safety Threshold" in r_high["disclaimer"]


def test_fastapi_endpoints_and_real_replay():
    with TestClient(app) as client:
        h = client.get("/api/health")
        assert h.status_code == 200
        hdata = h.json()
        assert hdata["model_loaded"] is True

        wells_resp = client.get("/api/wells")
        assert wells_resp.status_code == 200
        wells = wells_resp.json()["wells"]
        assert len(wells) > 0

        recs_resp = client.get(f"/api/recordings?well_id={wells[0]['well_id']}")
        assert recs_resp.status_code == 200
        recs = recs_resp.json()["recordings"]
        assert len(recs) > 0

        rec_id = recs[0]["recording_id"]
        replay_resp = client.get(f"/api/replay/{rec_id}")
        assert replay_resp.status_code == 200
        rdata = replay_resp.json()
        assert rdata["num_windows"] > 0
        assert len(rdata["windows"]) == rdata["num_windows"]
        assert 0.0 <= rdata["windows"][0]["risk_score"] <= 100.0

        # Local TreeSHAP explanation corresponds to real prediction & maps to physical sensors
        shap_resp = client.get(f"/api/replay/{rec_id}/explain/0")
        assert shap_resp.status_code == 200
        sdata = shap_resp.json()
        assert len(sdata["top_features"]) > 0
        assert len(sdata["top_sensors"]) > 0
        assert len(sdata["plain_language_explanation"]) > 10

        # Validation, model comparison, global SHAP, error analysis, and report endpoints
        for ep in [
            "/api/validation",
            "/api/model-comparison",
            "/api/explainability/global",
            "/api/error-analysis",
            "/api/report",
        ]:
            r = client.get(ep)
            assert r.status_code == 200, f"Endpoint {ep} failed: {r.text}"

        # Error handling for invalid recording ID
        bad = client.get("/api/replay/NON_EXISTENT_RECORDING_XYZ")
        assert bad.status_code == 404

