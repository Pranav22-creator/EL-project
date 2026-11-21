"""
Production-style Inference Engine loading saved artifacts once (never retrains at startup).

Executes the full real-data pipeline on any selected 3W oil-well recording:
  Raw 3W sensor observations
    -> Data validation & causal cleaning
    -> Causal time-series windowing
    -> Feature extraction
    -> Saved training-fit preprocessor
    -> Saved Final XGBoost classifier
    -> Class probabilities & confidence
    -> Causal consecutive-window early warning & Detection Lead Time
    -> Transparent 0–100 model-derived risk score
    -> On-demand cached local TreeSHAP & sensor-level explanation
"""

from __future__ import annotations

import json
import logging
from collections import OrderedDict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb

from ml.config_loader import load_config, resolve_path
from ml.data_loader import read_raw_recording
from ml.early_warning import evaluate_recording_early_warning
from ml.explainability import ShapExplainerService
from ml.feature_engineering import compute_window_sensor_deviation_score
from ml.severity import compute_risk_score
from ml.validation import validate_and_clean_recording
from ml.windowing import generate_windows_for_recording

logger = logging.getLogger("inference")


class OilWellInferenceEngine:
    """Loads saved XGBoost model, preprocessor, and SHAP explainer once for fast inference."""

    def __init__(self, config: Dict[str, Any] | None = None):
        self.config = config or load_config()
        model_path = resolve_path(self.config["paths"]["xgboost_model_dir"]) / "final_model.json"
        prep_dir = resolve_path(self.config["paths"]["preprocessing_dir"])
        meta_dir = resolve_path(self.config["paths"]["metadata_dir"])

        if not model_path.exists():
            raise FileNotFoundError(
                f"Saved final XGBoost model not found at {model_path}. "
                "Run `python run_pipeline.py` first to train and save the model."
            )

        self.model = xgb.XGBClassifier()
        self.model.load_model(str(model_path))

        self.preprocessor = joblib.load(prep_dir / "preprocessor.joblib")
        self.label_encoder = joblib.load(prep_dir / "label_encoder.joblib")
        with (prep_dir / "feature_config.json").open("r", encoding="utf-8") as f:
            self.feature_config = json.load(f)
        with (meta_dir / "model_metadata.json").open("r", encoding="utf-8") as f:
            self.model_metadata = json.load(f)

        self.selected_sensors: List[str] = self.feature_config["selected_sensors"]
        self.feature_names: List[str] = self.feature_config["feature_names"]
        self.feature_to_sensor: Dict[str, str] = self.feature_config["feature_to_sensor"]
        self.norm_dev_indices: List[int] = self.feature_config["norm_dev_feature_indices"]

        # Map encoded indices <-> original 3W class IDs & names
        self.encoded_to_orig: Dict[int, int] = {
            int(k): int(v["original_class_id"])
            for k, v in self.feature_config["encoded_class_map"].items()
        }
        self.orig_to_name: Dict[int, str] = {
            int(v["original_class_id"]): str(v["name"])
            for v in self.feature_config["encoded_class_map"].values()
        }
        # Also include full config class names for ground-truth display even if rare class excluded
        for cid, cname in self.config["dataset"]["class_names"].items():
            self.orig_to_name.setdefault(int(cid), str(cname))

        self.normal_col_idx: int = int(
            next((i for i, orig in self.encoded_to_orig.items() if orig == 0), 0)
        )

        # Initialize fast TreeExplainer once
        self.shap_service = ShapExplainerService(
            model=self.model,
            feature_names=self.feature_names,
            feature_to_sensor=self.feature_to_sensor,
        )

        # LRU cache for analyzed recordings and per-window SHAP explanations
        self._max_cached = int(self.config.get("replay", {}).get("max_cached_recordings", 8))
        self._recording_cache: OrderedDict[str, Dict[str, Any]] = OrderedDict()
        self._shap_cache: Dict[Tuple[str, int], Dict[str, Any]] = {}

        logger.info(
            "OilWellInferenceEngine ready: loaded XGBoost (%d classes, %d sensors, %d features).",
            len(self.encoded_to_orig),
            len(self.selected_sensors),
            len(self.feature_names),
        )

    def predict_feature_matrix(
        self,
        features_df: pd.DataFrame,
        meta_df: pd.DataFrame,
        timing_info: Dict[str, Any],
    ) -> Tuple[np.ndarray, Dict[str, Any], List[Dict[str, Any]]]:
        """Run preprocessor + XGBoost + early warning + risk score on extracted windows."""
        X_proc = self.preprocessor.transform(features_df)
        probs = self.model.predict_proba(X_proc)
        pred_enc = np.argmax(probs, axis=1)
        pred_orig = np.array([self.encoded_to_orig[int(i)] for i in pred_enc], dtype=np.int32)

        clip_val = float(self.config["preprocessing"].get("deviation_zscore_clip", 6.0))
        sensor_devs = np.array(
            [
                compute_window_sensor_deviation_score(
                    X_proc[i], self.norm_dev_indices, deviation_zscore_clip=clip_val
                )
                for i in range(len(X_proc))
            ],
            dtype=np.float64,
        )

        timestamps_iso = meta_df["window_end"].astype(str).tolist()
        ew_result = evaluate_recording_early_warning(
            timestamps_iso=timestamps_iso,
            probs=probs,
            pred_class_ids=pred_orig,
            normal_class_col=self.normal_col_idx,
            sensor_deviations=sensor_devs,
            config=self.config,
            timing_info=timing_info,
        )

        # Combine per-window predictions, probabilities, warning status, and risk score
        enriched_windows: List[Dict[str, Any]] = []
        for i, w_ew in enumerate(ew_result["windows"]):
            risk_info = compute_risk_score(
                abnormal_probability=w_ew["abnormal_probability"],
                sensor_deviation_score=w_ew["sensor_deviation_score"],
                consecutive_abnormal_windows=w_ew["consecutive_abnormal_windows"],
                config=self.config,
            )

            # Build full class probability map sorted descending
            class_probs = []
            for c_idx in range(probs.shape[1]):
                orig_id = self.encoded_to_orig[c_idx]
                class_probs.append(
                    {
                        "class_id": orig_id,
                        "class_name": self.orig_to_name.get(orig_id, f"Class {orig_id}"),
                        "probability": round(float(probs[i, c_idx]), 4),
                    }
                )
            class_probs.sort(key=lambda x: x["probability"], reverse=True)

            pred_id = int(pred_orig[i])
            actual_id = int(meta_df["target_class"].iloc[i])
            raw_lbl = int(meta_df["raw_label"].iloc[i])

            # Compute synchronized risk-aware status badge
            status = w_ew["warning_status"]
            if status == "EARLY WARNING" and risk_info["risk_score"] >= 76:
                status = "CRITICAL"
            elif status == "EARLY WARNING" and risk_info["risk_score"] >= 51:
                status = "HIGH RISK"

            enriched_windows.append(
                {
                    "window_idx": i,
                    "window_start": str(meta_df["window_start"].iloc[i]),
                    "window_end": str(meta_df["window_end"].iloc[i]),
                    "elapsed_seconds": float(meta_df["elapsed_seconds"].iloc[i]),
                    "actual_raw_label": raw_lbl,
                    "actual_class_id": actual_id,
                    "actual_class_name": self.orig_to_name.get(actual_id, f"Class {actual_id}"),
                    "is_transient_truth": bool(meta_df["is_transient"].iloc[i]),
                    "is_steady_event_truth": bool(meta_df["is_steady_event"].iloc[i]),
                    "predicted_encoded_idx": int(pred_enc[i]),
                    "predicted_class_id": pred_id,
                    "predicted_event": self.orig_to_name.get(pred_id, f"Class {pred_id}"),
                    "confidence": w_ew["model_confidence"],
                    "abnormal_probability": w_ew["abnormal_probability"],
                    "consecutive_abnormal_windows": w_ew["consecutive_abnormal_windows"],
                    "consecutive_warning_windows": w_ew["consecutive_warning_windows"],
                    "warning_status": status,
                    "raw_warning_stage": w_ew["warning_status"],
                    "is_reliable_warning": w_ew["is_reliable_warning"],
                    "sensor_deviation_score": w_ew["sensor_deviation_score"],
                    "risk_score": risk_info["risk_score"],
                    "risk_category": risk_info["risk_category"],
                    "risk_components": risk_info["components"],
                    "risk_disclaimer": risk_info["disclaimer"],
                    "class_probabilities": class_probs,
                }
            )

        return X_proc, ew_result, enriched_windows

    def analyze_recording_for_replay(
        self,
        recording_id: str,
        well_id: str,
        file_path: str,
        split_name: str = "unknown",
    ) -> Dict[str, Any]:
        """
        Load an actual unmodified 3W recording and execute the complete live pipeline
        (validation -> causal windowing -> feature extraction -> XGBoost -> early warning -> risk).

        Results are cached in an LRU dictionary so timeline seeking and replay are instantaneous.
        """
        if recording_id in self._recording_cache:
            self._recording_cache.move_to_end(recording_id)
            return self._recording_cache[recording_id]

        df_raw, ts_col, label_col, _ = read_raw_recording(file_path)
        prep_cfg = self.config["preprocessing"]
        df_clean, v_log = validate_and_clean_recording(
            df=df_raw,
            selected_sensors=self.selected_sensors,
            timestamp_col=ts_col,
            label_col=label_col,
            ffill_limit=int(prep_cfg.get("ffill_limit", 60)),
            expected_dt=float(prep_cfg.get("expected_sampling_seconds", 1.0)),
        )
        if len(df_clean) == 0:
            raise ValueError(f"Recording {recording_id} has no valid observations after validation.")

        # Replay covers the full recording timeline (adapting step stride only for multi-day recordings)
        max_replay_win = int(self.config.get("replay", {}).get("max_replay_windows", 600))
        meta_df, features_df, timing_info = generate_windows_for_recording(
            df_clean=df_clean,
            recording_id=recording_id,
            well_id=well_id,
            selected_sensors=self.selected_sensors,
            config=self.config,
            apply_sampling_cap=False,
            max_replay_windows=max_replay_win,
        )
        if len(meta_df) == 0:
            raise ValueError(
                f"Recording {recording_id} is shorter than the configured window size "
                f"({self.config['windowing']['window_size_seconds']}s)."
            )

        X_proc, ew_result, enriched_windows = self.predict_feature_matrix(
            features_df=features_df,
            meta_df=meta_df,
            timing_info=timing_info,
        )

        # Attach actual raw physical sensor values at each window_end for real sensor charts
        ts_index = pd.to_datetime(df_clean["timestamp"]).to_numpy()
        win_ends_dt = pd.to_datetime(meta_df["window_end"]).to_numpy()
        end_pos = np.clip(np.searchsorted(ts_index, win_ends_dt, side="right") - 1, 0, len(df_clean) - 1)
        raw_snap_df = df_clean.iloc[end_pos]

        sensor_series: List[Dict[str, Any]] = []
        for i in range(len(features_df)):
            point: Dict[str, Any] = {
                "window_idx": i,
                "timestamp": enriched_windows[i]["window_end"],
                "elapsed_seconds": enriched_windows[i]["elapsed_seconds"],
                "actual_class_id": enriched_windows[i]["actual_class_id"],
                "actual_raw_label": enriched_windows[i]["actual_raw_label"],
                "predicted_class_id": enriched_windows[i]["predicted_class_id"],
                "abnormal_probability": enriched_windows[i]["abnormal_probability"],
                "risk_score": enriched_windows[i]["risk_score"],
                "warning_status": enriched_windows[i]["warning_status"],
            }
            for sensor in self.selected_sensors:
                val = raw_snap_df[sensor].iloc[i] if sensor in raw_snap_df.columns else np.nan
                point[sensor] = None if not np.isfinite(val) else round(float(val), 4)
            sensor_series.append(point)

        # Build recent alerts log (state transitions into DEVELOPING / EARLY WARNING / HIGH RISK / CRITICAL)
        alerts = []
        prev_status = "NORMAL"
        for w in enriched_windows:
            cur_status = w["warning_status"]
            if cur_status != "NORMAL" and cur_status != prev_status:
                alerts.append(
                    {
                        "window_idx": w["window_idx"],
                        "timestamp": w["window_end"],
                        "elapsed_seconds": w["elapsed_seconds"],
                        "status": cur_status,
                        "predicted_event": w["predicted_event"],
                        "confidence": w["confidence"],
                        "abnormal_probability": w["abnormal_probability"],
                        "risk_score": w["risk_score"],
                        "risk_category": w["risk_category"],
                    }
                )
            prev_status = cur_status

        result = {
            "recording_id": recording_id,
            "well_id": well_id,
            "split": split_name,
            "file_path": file_path,
            "num_windows": len(enriched_windows),
            "window_size_seconds": self.config["windowing"]["window_size_seconds"],
            "step_size_seconds": self.config["windowing"]["step_size_seconds"],
            "selected_sensors": self.selected_sensors,
            "validation_log": v_log,
            "timing": {
                "has_abnormal_event": timing_info["has_abnormal_event"],
                "dominant_event_class": timing_info["dominant_event_class"],
                "dominant_event_name": self.orig_to_name.get(
                    int(timing_info["dominant_event_class"]),
                    f"Class {timing_info['dominant_event_class']}",
                ),
                "transient_start_time": ew_result["transient_start_time"],
                "event_start_time": ew_result["event_start_time"],
                "first_reliable_warning_time": ew_result["first_reliable_warning_time"],
                "first_reliable_warning_window_idx": ew_result["first_reliable_warning_window_idx"],
                "lead_time_available": ew_result["lead_time_available"],
                "lead_time_seconds": ew_result["lead_time_seconds"],
                "lead_time_minutes": ew_result["lead_time_minutes"],
                "lead_time_reason": ew_result["lead_time_reason"],
                "outcome": ew_result["outcome"],
                "num_warning_windows": ew_result["num_warning_windows"],
                "max_abnormal_probability": ew_result["max_abnormal_probability"],
            },
            "windows": enriched_windows,
            "sensor_series": sensor_series,
            "alerts": alerts,
            # Keep transformed matrix in memory for instant cached local SHAP lookup
            "_X_proc": X_proc,
        }

        self._recording_cache[recording_id] = result
        while len(self._recording_cache) > self._max_cached:
            evicted_id, _ = self._recording_cache.popitem(last=False)
            # Clear associated SHAP entries
            keys_to_del = [k for k in self._shap_cache if k[0] == evicted_id]
            for k in keys_to_del:
                del self._shap_cache[k]

        return result

    def get_window_shap_explanation(
        self,
        recording_id: str,
        window_idx: int,
        well_id: str,
        file_path: str,
        split_name: str = "unknown",
    ) -> Dict[str, Any]:
        """Compute (or return cached) exact local TreeSHAP explanation for a replay window."""
        cache_key = (recording_id, int(window_idx))
        if cache_key in self._shap_cache:
            return self._shap_cache[cache_key]

        rec_data = self.analyze_recording_for_replay(recording_id, well_id, file_path, split_name)
        n = rec_data["num_windows"]
        if window_idx < 0 or window_idx >= n:
            raise IndexError(f"window_idx {window_idx} out of range [0, {n - 1}] for {recording_id}")

        w = rec_data["windows"][window_idx]
        x_row = rec_data["_X_proc"][window_idx]

        exp_cfg = self.config["explainability"]
        explanation = self.shap_service.explain_single_prediction(
            X_row=x_row,
            class_idx=w["predicted_encoded_idx"],
            predicted_event_name=w["predicted_event"],
            confidence=w["confidence"],
            top_k_features=int(exp_cfg.get("top_k_features", 10)),
            top_k_sensors=int(exp_cfg.get("top_k_sensors", 6)),
        )
        explanation["recording_id"] = recording_id
        explanation["well_id"] = well_id
        explanation["window_idx"] = window_idx
        explanation["timestamp"] = w["window_end"]
        explanation["risk_score"] = w["risk_score"]
        explanation["risk_category"] = w["risk_category"]
        explanation["warning_status"] = w["warning_status"]
        explanation["abnormal_probability"] = w["abnormal_probability"]

        self._shap_cache[cache_key] = explanation
        return explanation

