"""
Step 5: Explainable AI using Exact TreeSHAP (Supports Two-Stage Hierarchical & Legacy Models).

WHAT IT DOES:
  Explains why the oil-well classifier made its prediction by identifying the
  TOP 3 most influential physical sensors, whether each sensor INCREASED or
  DECREASED the predicted event probability, a simple feature-importance bar chart,
  and one short plain-English explanation sentence.

HOW IT WORKS:
  - For the Two-Stage Hierarchical LightGBM + XGBoost ensemble, uses
    shap.TreeExplainer on Stage 1 (binary abnormal detector) when explaining
    Normal Operation and Stage 2 (fault-type classifier) when explaining any
    abnormal fault class.
  - For a legacy single XGBoost model, uses shap.TreeExplainer directly.
  - Aggregates the 6 statistical feature SHAP values back to each physical sensor.
"""

from __future__ import annotations

from typing import Any, Dict, List

import numpy as np
import shap

from ml.features import FEATURE_DESCRIPTIONS
from ml.hierarchical_model import HierarchicalOilWellModel


def _class_shap_row(shap_vals: Any, class_idx: int) -> np.ndarray:
    """Normalize SHAP output across versions into a 1D feature vector for class_idx."""
    if isinstance(shap_vals, list):
        return np.asarray(shap_vals[min(class_idx, len(shap_vals) - 1)], dtype=np.float64).ravel()
    arr = np.asarray(shap_vals, dtype=np.float64)
    if arr.ndim == 3:
        return arr[0, :, min(class_idx, arr.shape[2] - 1)]
    if arr.ndim == 2:
        return arr[0]
    return arr.ravel()


def _global_mean_abs(shap_vals: Any) -> np.ndarray:
    """Compute average |SHAP| per feature across samples (and classes if multiclass)."""
    if isinstance(shap_vals, list):
        stacked = np.stack([np.abs(np.asarray(v, dtype=np.float64)) for v in shap_vals], axis=-1)
        return np.mean(stacked, axis=(0, 2))
    arr = np.abs(np.asarray(shap_vals, dtype=np.float64))
    if arr.ndim == 3:
        return np.mean(arr, axis=(0, 2))
    if arr.ndim == 2:
        return np.mean(arr, axis=0)
    return arr


class SimpleShapExplainer:
    """Fast exact TreeSHAP explainer for Two-Stage Hierarchical or single XGBoost models."""

    def __init__(
        self,
        model: Any,
        feature_names: List[str],
        feature_to_sensor: Dict[str, str],
        sensor_meta: Dict[str, Dict[str, str]],
        normal_col: int = 0,
    ):
        self.model = model
        self.feature_names = list(feature_names)
        self.feature_to_sensor = dict(feature_to_sensor)
        self.sensor_meta = dict(sensor_meta)
        self.normal_col = int(normal_col)

        self.is_hierarchical = isinstance(model, HierarchicalOilWellModel)
        if self.is_hierarchical:
            self.explainer_s1 = shap.TreeExplainer(model.stage1_xgb)
            if model.stage2_xgb is not None:
                self.explainer_s2 = shap.TreeExplainer(model.stage2_xgb)
            else:
                self.explainer_s2 = self.explainer_s1
            self.explainer = self.explainer_s2
            self.abn_col_to_local: Dict[int, int] = {
                int(c): i for i, c in enumerate(model.abn_classes_)
            }
            self._model_label = "Two-Stage Hierarchical LightGBM + XGBoost"
        else:
            self.explainer_s1 = shap.TreeExplainer(model)
            self.explainer_s2 = self.explainer_s1
            self.explainer = self.explainer_s1
            self.abn_col_to_local = {}
            self._model_label = "XGBoost"

    def _friendly_sensor(self, sensor_id: str) -> str:
        meta = self.sensor_meta.get(sensor_id, {})
        label = meta.get("label")
        return f"{label} ({sensor_id})" if label else sensor_id

    def _friendly_group(self, sensor_id: str) -> str:
        return self.sensor_meta.get(sensor_id, {}).get("group", "sensor").lower()

    def compute_global_importance(
        self,
        X_samples: np.ndarray,
        max_samples: int = 1200,
        seed: int = 42,
    ) -> Dict[str, Any]:
        """Compute overall sensor and feature importance on unseen test windows."""
        n = len(X_samples)
        if n == 0:
            return {"top_sensors": [], "top_features": [], "samples_used": 0}

        if n > max_samples:
            rng = np.random.default_rng(seed)
            X_sub = np.asarray(X_samples[rng.choice(n, size=max_samples, replace=False)], dtype=np.float32)
        else:
            X_sub = np.asarray(X_samples, dtype=np.float32)

        if self.is_hierarchical and self.explainer_s2 is not self.explainer_s1:
            imp_s1 = _global_mean_abs(self.explainer_s1.shap_values(X_sub))
            imp_s2 = _global_mean_abs(self.explainer_s2.shap_values(X_sub))
            n1 = imp_s1 / (float(np.sum(imp_s1)) or 1.0)
            n2 = imp_s2 / (float(np.sum(imp_s2)) or 1.0)
            mean_abs = 0.5 * (n1 + n2)
        else:
            mean_abs = _global_mean_abs(self.explainer_s1.shap_values(X_sub))

        sensor_totals: Dict[str, float] = {}
        features_out = []
        for i, fname in enumerate(self.feature_names):
            val = float(mean_abs[i])
            sensor = self.feature_to_sensor[fname]
            suffix = fname.split("__")[1] if "__" in fname else fname
            sensor_totals[sensor] = sensor_totals.get(sensor, 0.0) + val
            features_out.append(
                {
                    "feature": fname,
                    "label": f"{sensor} - {FEATURE_DESCRIPTIONS.get(suffix, suffix)}",
                    "sensor": sensor,
                    "importance": round(val, 5),
                }
            )

        features_out.sort(key=lambda x: x["importance"], reverse=True)
        tot = sum(sensor_totals.values()) or 1.0
        sensors_out = [
            {
                "sensor": s,
                "label": self._friendly_sensor(s),
                "group": self.sensor_meta.get(s, {}).get("group", "Other"),
                "importance": round(v, 5),
                "share_pct": round(100.0 * v / tot, 1),
            }
            for s, v in sorted(sensor_totals.items(), key=lambda kv: kv[1], reverse=True)
        ]

        return {
            "samples_used": int(len(X_sub)),
            "top_sensors": sensors_out,
            "top_features": features_out[:10],
            "note": (
                f"SHAP reflects feature contributions in the {self._model_label} "
                "XGBoost component(s), not proven physical causality in an oil well."
            ),
        }

    def explain_window(
        self,
        X_row: np.ndarray,
        class_idx: int,
        predicted_event: str,
        confidence: float,
        warning_status: str = "NORMAL",
        top_sensors_count: int = 3,
        bar_features_count: int = 6,
    ) -> Dict[str, Any]:
        """Generate Top-3 sensor attribution, simple bar chart data, and 1 plain-English sentence."""
        x_2d = np.asarray(X_row, dtype=np.float32).reshape(1, -1)

        if self.is_hierarchical:
            if int(class_idx) == self.normal_col or self.explainer_s2 is self.explainer_s1:
                # Negative of Stage-1 abnormal log-odds SHAP = contribution toward Normal Operation
                sv = -_class_shap_row(self.explainer_s1.shap_values(x_2d), 0)
            else:
                local_idx = self.abn_col_to_local.get(int(class_idx), 0)
                sv = _class_shap_row(self.explainer_s2.shap_values(x_2d), local_idx)
        else:
            sv = _class_shap_row(self.explainer_s1.shap_values(x_2d), int(class_idx))

        sensor_net: Dict[str, float] = {}
        sensor_abs: Dict[str, float] = {}
        sensor_top_metric: Dict[str, tuple] = {}
        feat_items = []

        for i, fname in enumerate(self.feature_names):
            val = float(sv[i])
            sensor = self.feature_to_sensor[fname]
            suffix = fname.split("__")[1] if "__" in fname else fname
            desc = FEATURE_DESCRIPTIONS.get(suffix, suffix)

            sensor_net[sensor] = sensor_net.get(sensor, 0.0) + val
            sensor_abs[sensor] = sensor_abs.get(sensor, 0.0) + abs(val)
            if sensor not in sensor_top_metric or abs(val) > abs(sensor_top_metric[sensor][1]):
                sensor_top_metric[sensor] = (desc, val)

            feat_items.append(
                {
                    "feature": fname,
                    "label": f"{sensor}: {desc}",
                    "sensor": sensor,
                    "impact": round(val, 4),
                    "abs_impact": round(abs(val), 4),
                    "effect": "Increased" if val >= 0 else "Decreased",
                }
            )

        feat_items.sort(key=lambda x: x["abs_impact"], reverse=True)

        sensor_items = []
        for s in sensor_net:
            net = sensor_net[s]
            metric_desc, _ = sensor_top_metric[s]
            sensor_items.append(
                {
                    "sensor": s,
                    "label": self._friendly_sensor(s),
                    "group": self.sensor_meta.get(s, {}).get("group", "Other"),
                    "impact": round(net, 4),
                    "abs_impact": round(sensor_abs[s], 4),
                    "effect": "Increased" if net >= 0 else "Decreased",
                    "main_behaviour": metric_desc,
                }
            )
        sensor_items.sort(key=lambda x: x["abs_impact"], reverse=True)
        top_3 = sensor_items[:top_sensors_count]

        sentence = self._build_short_explanation(predicted_event, confidence, warning_status, top_3)

        return {
            "predicted_event": predicted_event,
            "confidence": round(float(confidence), 4),
            "warning_status": warning_status,
            "top_sensors": top_3,
            "top_features": feat_items[:bar_features_count],
            "plain_english_explanation": sentence,
            "note": (
                f"SHAP shows which sensor measurements influenced the {self._model_label} "
                "XGBoost component's prediction, not proven physical causality."
            ),
        }

    def _build_short_explanation(
        self,
        predicted_event: str,
        confidence: float,
        warning_status: str,
        top_3: List[Dict[str, Any]],
    ) -> str:
        if not top_3:
            return f"The model predicted {predicted_event} with {confidence * 100:.0f}% confidence."

        increasing = [s for s in top_3 if s["effect"] == "Increased"]
        drivers = increasing[:2] if increasing else top_3[:2]
        driver_text = " and ".join(
            f"{self._friendly_group(s['sensor'])} ({s['sensor']})" for s in drivers
        )
        if warning_status == "NORMAL" and predicted_event == "Normal Operation":
            return (
                f"The model identified Normal Operation ({confidence * 100:.0f}% confidence) "
                f"primarily because {driver_text} measurements remained consistent with normal behaviour."
            )
        if warning_status != "NORMAL":
            return (
                f"The model raised a {warning_status} alert for {predicted_event} "
                f"primarily due to changes in {driver_text} measurements."
            )
        return (
            f"The model identified {predicted_event} ({confidence * 100:.0f}% confidence) "
            f"primarily due to changes in {driver_text} measurements."
        )
