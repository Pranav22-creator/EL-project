"""
Real-Data Replay & Inference Engine (Loads Saved XGBoost Model Once).

WHAT IT DOES:
  Loads the saved XGBoost classifier, label encoder, and TreeSHAP explainer once
  when the backend starts. When the user selects any real 3W oil-well recording,
  it runs the exact same cleaning -> 60s windowing -> 6-feature extraction ->
  XGBoost prediction -> 3-state early warning -> 0-100 risk score pipeline.

WHY IT IS REQUIRED:
  Guarantees the dashboard displays genuine predictions from actual 3W sensor
  readings without retraining the model on startup.

HOW IT WORKS:
  - Uses an in-memory LRU cache so seeking or replaying a recording is instant.
  - Computes local TreeSHAP explanations on demand and caches them per window.

WHAT OUTPUT IT PRODUCES:
  - Complete replay timeline (actual sensor values, predicted event, confidence,
    class probabilities, warning status, 0-100 risk score, alerts, lead time)
    plus on-demand Top-3 sensor SHAP explanations.
"""

from __future__ import annotations

import json
import logging
import threading
from collections import OrderedDict
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb

from ml.dataset import (
    analyze_event_timing,
    load_config,
    read_and_clean_recording,
    resolve_path,
    slice_time_windows,
)
from ml.explain import SimpleShapExplainer
from ml.features import extract_simple_features
from ml.hierarchical_model import HierarchicalOilWellModel, predict_from_probs
from ml.warning_and_risk import evaluate_early_warning_and_risk

logger = logging.getLogger("ml.inference")


class OilWellInferenceEngine:
    """Loads saved XGBoost & SHAP artifacts once and serves real 3W dataset replay."""

    def __init__(self, config: Dict[str, Any] | None = None):
        self.config = config or load_config()
        model_dir = resolve_path(self.config["paths"]["xgboost_model_dir"])
        hier_meta_path = model_dir / "hierarchical_meta.json"
        legacy_model_path = model_dir / "final_model.json"
        prep_dir = resolve_path(self.config["paths"]["preprocessing_dir"])

        if hier_meta_path.exists():
            self.model: Any = HierarchicalOilWellModel.load(model_dir)
        elif legacy_model_path.exists():
            legacy = xgb.XGBClassifier()
            legacy.load_model(str(legacy_model_path))
            self.model = legacy
        else:
            raise FileNotFoundError(
                f"Trained model not found in {model_dir}. Run `python run_pipeline.py` first."
            )

        self.label_encoder = joblib.load(prep_dir / "label_encoder.joblib")
        with (prep_dir / "feature_config.json").open("r", encoding="utf-8") as f:
            self.feature_config = json.load(f)

        self.selected_sensors: List[str] = self.feature_config["selected_sensors"]
        self.sensor_meta: Dict[str, Dict[str, str]] = self.feature_config["sensor_meta"]
        self.feature_names: List[str] = self.feature_config["feature_names"]
        self.feature_to_sensor: Dict[str, str] = self.feature_config["feature_to_sensor"]

        self.class_names: Dict[int, str] = {
            int(k): str(v) for k, v in self.config["dataset"]["class_names"].items()
        }
        self.encoded_to_orig: Dict[int, int] = {
            int(i): int(orig) for i, orig in enumerate(self.label_encoder.classes_)
        }
        self.normal_col: int = next(
            (i for i, orig in self.encoded_to_orig.items() if orig == 0), 0
        )

        self.shap_explainer = SimpleShapExplainer(
            model=self.model,
            feature_names=self.feature_names,
            feature_to_sensor=self.feature_to_sensor,
            sensor_meta=self.sensor_meta,
            normal_col=self.normal_col,
        )

        self._max_cache = int(self.config.get("replay", {}).get("max_cached_recordings", 8))
        self._replay_cache: OrderedDict[str, Dict[str, Any]] = OrderedDict()
        self._shap_cache: Dict[Tuple[str, int], Dict[str, Any]] = {}
        self._lock = threading.RLock()

        logger.info(
            "Inference engine ready: XGBoost (%d classes, %d sensors, %d features).",
            len(self.encoded_to_orig),
            len(self.selected_sensors),
            len(self.feature_names),
        )

    def replay_recording(
        self,
        recording_id: str,
        well_id: str,
        file_path: str,
        split_name: str,
    ) -> Dict[str, Any]:
        """Run full real-data pipeline on one unmodified 3W recording (thread-safe LRU cache)."""
        with self._lock:
            if recording_id in self._replay_cache:
                self._replay_cache.move_to_end(recording_id)
                return self._replay_cache[recording_id]

        w_cfg = self.config["windowing"]
        df_clean, _ = read_and_clean_recording(
            file_path,
            selected_sensors=self.selected_sensors,
            ffill_limit=int(w_cfg.get("ffill_limit", 60)),
        )
        if len(df_clean) == 0:
            raise ValueError(f"Recording {recording_id} has no valid observations.")

        raw_labels = df_clean["raw_label"].to_numpy(dtype=np.int32)
        timing = analyze_event_timing(df_clean["timestamp"], raw_labels)
        max_win = int(self.config.get("replay", {}).get("max_replay_windows", 500))
        slices, t_sec = slice_time_windows(
            df_clean,
            window_seconds=float(w_cfg["window_size_seconds"]),
            step_seconds=float(w_cfg["step_size_seconds"]),
            max_windows=max_win,
            for_replay=True,
        )
        if not slices:
            raise ValueError(f"Recording {recording_id} is too short for a 60s window.")

        sensor_mat = df_clean[self.selected_sensors].to_numpy(dtype=np.float64, copy=False)
        X_proc, dev_scores = extract_simple_features(sensor_mat, self.selected_sensors, slices)

        probs = self.model.predict_proba(X_proc)
        warn_thresh = float(self.config["early_warning"].get("warning_threshold", 0.45))
        pred_enc = predict_from_probs(probs, normal_col=self.normal_col, warning_threshold=warn_thresh)
        ts_list = [pd.Timestamp(df_clean["timestamp"].iloc[e - 1]).isoformat() for _, e in slices]

        ew = evaluate_early_warning_and_risk(
            timestamps_iso=ts_list,
            probs=probs,
            normal_col_idx=self.normal_col,
            sensor_deviations=dev_scores,
            config=self.config,
            timing_info=timing,
        )

        map_trans = bool(self.config["dataset"].get("map_transient_to_event_class", True))
        windows: List[Dict[str, Any]] = []
        sensor_series: List[Dict[str, Any]] = []
        alerts: List[Dict[str, Any]] = []
        prev_status = "NORMAL"

        event_start_idx: Optional[int] = None
        for i, (s_idx, e_idx) in enumerate(slices):
            end_row = e_idx - 1
            raw_lbl = int(raw_labels[end_row])
            actual_cls = (raw_lbl - 100) if (map_trans and raw_lbl >= 100) else raw_lbl
            if event_start_idx is None and 1 <= raw_lbl < 100:
                event_start_idx = i

            raw_pred_enc = int(pred_enc[i])
            raw_pred_cls = self.encoded_to_orig[raw_pred_enc]
            w_ew = ew["windows"][i]
            cur_status = w_ew["warning_status"]

            # Identify the top abnormal class (excluding Normal class 0)
            abn_probs = probs[i].copy()
            if 0 <= self.normal_col < len(abn_probs):
                abn_probs[self.normal_col] = -1.0
            top_abn_enc = int(np.argmax(abn_probs))
            top_abn_cls = self.encoded_to_orig[top_abn_enc]
            top_abn_name = self.class_names.get(top_abn_cls, f"Event {top_abn_cls}")

            # BUG-01 FIX: Prevent contradictory WARNING/CRITICAL badge paired with "Normal Operation".
            # When total abnormal probability >= warning_threshold (WARNING/CRITICAL) while argmax
            # was still Normal due to probability split across multiple fault classes, display and
            # explain the leading abnormal event driving the alert.
            if cur_status != "NORMAL" and raw_pred_cls == 0:
                pred_cls = top_abn_cls
                pred_name = top_abn_name
                explain_enc = top_abn_enc
            else:
                pred_cls = raw_pred_cls
                pred_name = self.class_names.get(pred_cls, f"Event {pred_cls}")
                explain_enc = raw_pred_enc

            event_probs = sorted(
                [
                    {
                        "class_id": self.encoded_to_orig[c],
                        "class_name": self.class_names.get(self.encoded_to_orig[c], f"Event {c}"),
                        "probability": round(float(probs[i, c]), 4),
                    }
                    for c in range(probs.shape[1])
                ],
                key=lambda x: x["probability"],
                reverse=True,
            )

            windows.append(
                {
                    "window_idx": i,
                    "timestamp": ts_list[i],
                    "elapsed_seconds": round(float(t_sec[end_row]), 1),
                    "actual_event": self.class_names.get(actual_cls, f"Event {actual_cls}"),
                    "predicted_encoded_idx": explain_enc,
                    "predicted_class_id": pred_cls,
                    "predicted_event": pred_name,
                    "confidence": w_ew["confidence"],
                    "abnormal_probability": w_ew["abnormal_probability"],
                    "warning_status": cur_status,
                    "risk_score": w_ew["risk_score"],
                    "risk_category": w_ew["risk_category"],
                    "risk_breakdown": w_ew["risk_breakdown"],
                    "risk_disclaimer": w_ew["risk_disclaimer"],
                    "consecutive_abnormal_windows": w_ew["consecutive_abnormal_windows"],
                    "event_probabilities": event_probs,
                }
            )

            # Actual unmodified physical sensor readings at window end
            pt: Dict[str, Any] = {
                "window_idx": i,
                "timestamp": ts_list[i],
                "abnormal_probability_pct": round(w_ew["abnormal_probability"] * 100.0, 1),
                "risk_score": w_ew["risk_score"],
                "warning_status": cur_status,
            }
            for s in self.selected_sensors:
                v = df_clean[s].iloc[end_row]
                pt[s] = None if not np.isfinite(v) else round(float(v), 4)
            sensor_series.append(pt)

            if cur_status != "NORMAL" and cur_status != prev_status:
                alerts.append(
                    {
                        "window_idx": i,
                        "timestamp": ts_list[i],
                        "status": cur_status,
                        "predicted_event": pred_name,
                        "confidence": w_ew["confidence"],
                        "risk_score": w_ew["risk_score"],
                        "risk_category": w_ew["risk_category"],
                    }
                )
            prev_status = cur_status

        dom_cls = int(timing["dominant_event_class"])
        result = {
            "recording_id": recording_id,
            "well_id": well_id,
            "split": split_name,
            "num_windows": len(windows),
            "selected_sensors": self.selected_sensors,
            "sensor_meta": self.sensor_meta,
            "overview_key_sensors": self.config["dataset"]["overview_key_sensors"],
            "timing": {
                "dominant_event": self.class_names.get(dom_cls, f"Event {dom_cls}"),
                "first_warning_time": ew["first_warning_time"],
                "first_critical_time": ew["first_critical_time"],
                "first_critical_idx": ew["first_critical_idx"],
                "event_start_time": ew["event_start_time"],
                "event_start_idx": event_start_idx,
                "lead_time_available": ew["lead_time_available"],
                "lead_time_seconds": ew["lead_time_seconds"],
                "lead_time_minutes": ew["lead_time_minutes"],
                "lead_time_reason": ew["lead_time_reason"],
                "outcome": ew["outcome"],
            },
            "windows": windows,
            "sensor_series": sensor_series,
            "alerts": alerts,
            "_X_proc": X_proc,
        }

        with self._lock:
            self._replay_cache[recording_id] = result
            while len(self._replay_cache) > self._max_cache:
                evicted, _ = self._replay_cache.popitem(last=False)
                for k in [key for key in list(self._shap_cache.keys()) if key[0] == evicted]:
                    self._shap_cache.pop(k, None)
        return result

    def explain_replay_window(
        self,
        recording_id: str,
        window_idx: int,
        well_id: str,
        file_path: str,
        split_name: str,
    ) -> Dict[str, Any]:
        """Return cached Top-3 sensor SHAP explanation + plain-English sentence for one window."""
        key = (recording_id, int(window_idx))
        with self._lock:
            if key in self._shap_cache:
                return self._shap_cache[key]

        rec = self.replay_recording(recording_id, well_id, file_path, split_name)
        if window_idx < 0 or window_idx >= rec["num_windows"]:
            raise IndexError(f"window_idx {window_idx} out of bounds [0, {rec['num_windows'] - 1}]")

        w = rec["windows"][window_idx]
        x_row = rec["_X_proc"][window_idx]
        exp_cfg = self.config["explainability"]
        exp = self.shap_explainer.explain_window(
            X_row=x_row,
            class_idx=w["predicted_encoded_idx"],
            predicted_event=w["predicted_event"],
            confidence=w["confidence"],
            warning_status=w["warning_status"],
            top_sensors_count=int(exp_cfg.get("top_sensors_count", 3)),
            bar_features_count=int(exp_cfg.get("bar_chart_features_count", 6)),
        )
        exp["window_idx"] = window_idx
        exp["timestamp"] = w["timestamp"]
        with self._lock:
            self._shap_cache[key] = exp
        return exp
