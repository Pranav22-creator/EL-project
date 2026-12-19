"""
Comprehensive Component, Regression, and End-to-End Acceptance Test Suite.

Verifies:
  1. Zero well leakage between Training Wells and Unseen Test Wells + 6 features/sensor.
  2. Late-online sensor causal baseline extraction (no silent zero-out).
  3. Saved XGBoost model reload determinism + confusion matrix consistency.
  4. Transparent 0-100 Risk Score formula, continuous boundary brackets, and disclaimer.
  5. 3-state Early-Warning state machine + direct-jump first_warning_time tracking.
  6. TreeSHAP additivity + zero WARNING/CRITICAL vs Normal Operation contradictions.
  7. Thread-safe concurrent replay & SHAP caching.
  8. Full FastAPI REST endpoints + 404/400/422 input validation error handling.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json

import joblib
import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from backend.main import app
from ml.dataset import load_config, resolve_path
from ml.features import extract_simple_features
from ml.hierarchical_model import HierarchicalOilWellModel
from ml.inference import OilWellInferenceEngine
from ml.warning_and_risk import (
    categorize_risk,
    compute_simple_risk_score,
    evaluate_early_warning_and_risk,
)


def test_zero_well_leakage_and_simple_features():
    cfg = load_config()
    proc_dir = resolve_path(cfg["dataset"]["processed_dir"])
    prep_dir = resolve_path(cfg["paths"]["preprocessing_dir"])

    meta = pd.read_parquet(proc_dir / "window_metadata.parquet")
    feats = pd.read_parquet(proc_dir / "feature_matrix.parquet")
    assert len(meta) == len(feats) and len(meta) > 0

    train_wells = set(meta.loc[meta["split"] == "train", "well_id"])
    test_wells = set(meta.loc[meta["split"] == "test", "well_id"])
    assert len(train_wells) > 0 and len(test_wells) > 0
    assert train_wells.isdisjoint(test_wells), "Leakage: well appears in both train and test!"

    with (prep_dir / "feature_config.json").open("r", encoding="utf-8") as f:
        fcfg = json.load(f)
    assert fcfg["features_per_sensor"] == 6
    assert fcfg["num_features"] == len(fcfg["selected_sensors"]) * 6


def test_late_online_sensor_not_zeroed_out():
    """BUG-03 regression: sensor coming online mid-recording must keep real std & change."""
    mat = np.full((600, 1), np.nan)
    mat[300:, 0] = np.linspace(100.0, 150.0, 300)
    slices = [(i * 60, (i + 1) * 60) for i in range(10)]
    X_syn, _ = extract_simple_features(mat, ["P-TPT"], slices, baseline_windows=10)
    # Windows 0..4 are NaN; window 5 (first online window) must have non-zero std and change
    assert np.isnan(X_syn[0, 0])
    assert X_syn[5, 1] > 0.01, f"Expected positive std on first online window, got {X_syn[5, 1]}"
    assert X_syn[5, 4] > 0.05, f"Expected positive 60s change on first online window, got {X_syn[5, 4]}"


def test_xgboost_reproducibility_shap_additivity_and_metrics_match():
    cfg = load_config()
    proc_dir = resolve_path(cfg["dataset"]["processed_dir"])
    prep_dir = resolve_path(cfg["paths"]["preprocessing_dir"])
    model_dir = resolve_path(cfg["paths"]["xgboost_model_dir"])
    metrics_dir = resolve_path(cfg["paths"]["metrics_dir"])

    meta = pd.read_parquet(proc_dir / "window_metadata.parquet")
    feats = pd.read_parquet(proc_dir / "feature_matrix.parquet")
    le = joblib.load(prep_dir / "label_encoder.joblib")

    m1 = HierarchicalOilWellModel.load(model_dir)
    m2 = HierarchicalOilWellModel.load(model_dir)

    te = (meta["split"] == "test").to_numpy()
    X_test = feats.loc[te].to_numpy(dtype=np.float32)
    y_test = le.transform(meta.loc[te, "target_class"].to_numpy())
    assert np.allclose(m1.predict_proba(X_test), m2.predict_proba(X_test), atol=1e-6)

    # Exact TreeSHAP additivity check on BOTH Stage 1 (binary) and Stage 2 (multiclass) XGBoost
    eng = OilWellInferenceEngine(cfg)
    X_sub = X_test[:10]

    # Stage 1 binary XGBoost additivity
    margins_s1 = eng.model.stage1_xgb.predict(X_sub, output_margin=True)
    sv_s1 = np.asarray(eng.shap_explainer.explainer_s1.shap_values(X_sub))
    base_s1 = float(np.asarray(eng.shap_explainer.explainer_s1.expected_value).ravel()[0])
    assert float(np.max(np.abs((base_s1 + sv_s1.sum(axis=1)) - margins_s1))) < 1e-3

    # Stage 2 multiclass XGBoost additivity
    margins_s2 = eng.model.stage2_xgb.predict(X_sub, output_margin=True)
    sv_s2 = np.asarray(eng.shap_explainer.explainer_s2.shap_values(X_sub))
    base_s2 = np.asarray(eng.shap_explainer.explainer_s2.expected_value).ravel()
    assert float(np.max(np.abs((base_s2[None, :] + sv_s2.sum(axis=1)) - margins_s2))) < 1e-3

    with (metrics_dir / "evaluation_summary.json").open("r", encoding="utf-8") as f:
        ev = json.load(f)
    cm = np.asarray(ev["test_metrics"]["confusion_matrix"])
    assert int(cm.sum()) == len(y_test)
    assert ev["test_metrics"]["accuracy"] >= 0.50, (
        f"Expected unseen-well accuracy >= 0.50, got {ev['test_metrics']['accuracy']}"
    )


def test_risk_score_formula_boundaries_and_early_warning():
    """BUG-05 & BUG-06 regression: continuous brackets & direct-jump first_warning_time."""
    cfg = load_config()
    cats = cfg["severity"]["categories"]
    assert categorize_risk(0.0, cats) == "Low Risk"
    assert categorize_risk(25.0, cats) == "Low Risk"
    assert categorize_risk(25.1, cats) == "Moderate Risk"
    assert categorize_risk(50.0, cats) == "Moderate Risk"
    assert categorize_risk(50.1, cats) == "High Risk"
    assert categorize_risk(75.0, cats) == "High Risk"
    assert categorize_risk(75.1, cats) == "Critical Risk"
    assert categorize_risk(100.0, cats) == "Critical Risk"

    high = compute_simple_risk_score(0.90, 0.80, 5, cfg)
    assert high["risk_score"] == 90.0
    assert high["risk_category"] == "Critical Risk"
    assert "Not an Industrial Safety Threshold" in high["disclaimer"]

    # Direct-jump test with consecutive_windows_for_critical = 1
    cfg_jump = json.loads(json.dumps(cfg))
    cfg_jump["early_warning"]["consecutive_windows_for_critical"] = 1
    probs = np.array([[0.90, 0.10], [0.10, 0.90]], dtype=np.float64)
    ew = evaluate_early_warning_and_risk(
        timestamps_iso=["2026-01-01T00:00:00", "2026-01-01T00:01:00"],
        probs=probs,
        normal_col_idx=0,
        sensor_deviations=np.array([0.05, 0.80]),
        config=cfg_jump,
        timing_info={"has_abnormal_event": True, "lead_time_eligible": True, "event_start_time": "2026-01-01T00:05:00"},
    )
    assert ew["windows"][1]["warning_status"] == "CRITICAL"
    assert ew["first_warning_time"] == "2026-01-01T00:01:00"
    assert ew["first_critical_time"] == "2026-01-01T00:01:00"
    assert ew["lead_time_seconds"] == 240.0


def test_no_warning_normal_contradiction_and_thread_safety():
    """BUG-01 & BUG-04 regression: no WARNING/CRITICAL paired with Normal Operation + concurrent cache safety."""
    cfg = load_config()
    eng = OilWellInferenceEngine(cfg)
    cat = json.load(open(resolve_path(cfg["dataset"]["processed_dir"]) / "recording_catalog.json"))
    test_recs = [r for r in cat if r.get("split") == "test" and r.get("has_abnormal_event")][:6]

    def _resolve_rec_path(rec):
        raw_dir = resolve_path(cfg["dataset"]["raw_dir"])
        rel = rec.get("relative_path", "")
        if rel and (raw_dir / rel).exists():
            return str(raw_dir / rel)
        return rec["file_path"]

    def _run_one(rec):
        fp = _resolve_rec_path(rec)
        rep = eng.replay_recording(rec["recording_id"], rec["well_id"], fp, "test")
        for w in rep["windows"]:
            if w["warning_status"] in ("WARNING", "CRITICAL"):
                assert w["predicted_class_id"] != 0, "Contradiction: WARNING/CRITICAL with Normal Operation!"
                assert w["predicted_event"] != "Normal Operation"
        # Also verify explanation on first warning window if present
        warn_w = next((w for w in rep["windows"] if w["warning_status"] != "NORMAL"), None)
        if warn_w:
            exp = eng.explain_replay_window(
                rec["recording_id"], warn_w["window_idx"], rec["well_id"], fp, "test"
            )
            assert "consistent with normal behaviour" not in exp["plain_english_explanation"]
        return rep["num_windows"]

    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(_run_one, test_recs))
    assert all(n > 0 for n in results)


def test_simplified_fastapi_endpoints_and_validation():
    """BUG-07 regression: verify all 6 endpoints + 404/400/422 error handling."""
    with TestClient(app) as client:
        h = client.get("/api/health")
        assert h.status_code == 200 and h.json()["model_loaded"] is True

        wells = client.get("/api/wells").json()["wells"]
        assert len(wells) > 0

        recs = client.get(f"/api/recordings?well_id={wells[0]['well_id']}").json()["recordings"]
        assert len(recs) > 0

        # Invalid well_id must return 404
        assert client.get("/api/recordings?well_id=WELL-99999").status_code == 404

        rid = recs[0]["recording_id"]
        rep = client.get(f"/api/replay/{rid}")
        assert rep.status_code == 200
        rdata = rep.json()
        assert rdata["num_windows"] > 0
        assert rdata["windows"][0]["warning_status"] in {"NORMAL", "WARNING", "CRITICAL"}
        assert "event_start_idx" in rdata["timing"]

        exp = client.get(f"/api/replay/{rid}/explain/0")
        assert exp.status_code == 200
        edata = exp.json()
        assert 1 <= len(edata["top_sensors"]) <= 3
        assert edata["top_sensors"][0]["effect"] in {"Increased", "Decreased"}
        assert len(edata["plain_english_explanation"]) > 15

        # Negative window_idx -> 422, out-of-range -> 400, invalid recording -> 404
        assert client.get(f"/api/replay/{rid}/explain/-1").status_code == 422
        assert client.get(f"/api/replay/{rid}/explain/999999").status_code == 400
        assert client.get("/api/replay/INVALID_REC_ID").status_code == 404

        perf = client.get("/api/performance")
        assert perf.status_code == 200
        assert perf.json()["dataset"]["features_per_sensor"] == 6
