"""
Step 5: Simple Explainable AI using TreeSHAP.

WHAT IT DOES:
  Explains why the XGBoost classifier made its prediction by identifying the
  TOP 3 most influential physical sensors, whether each sensor INCREASED or
  DECREASED the predicted event probability, a simple feature-importance bar chart,
  and one short plain-English explanation sentence.

WHY IT IS REQUIRED:
  Engineers need to know which sensor changes drove an alert before acting on it.
  Black-box predictions alone cannot be trusted in industrial monitoring.

HOW IT WORKS:
  - Uses shap.TreeExplainer directly on the trained XGBoost model.
  - Sums the SHAP values of the 6 statistical features belonging to each physical
    sensor (e.g., P-TPT__mean_shift + P-TPT__std + ... -> P-TPT).
  - Ranks sensors by total impact and generates one clear English sentence from the
    actual top sensors.

WHAT OUTPUT IT PRODUCES:
  - Top 3 sensors with direction ("Increased" or "Decreased")
  - Simple top-6 feature bar chart data with plain-English feature labels
  - One short plain-English explanation grounded in real SHAP results
"""

from __future__ import annotations

from typing import Any, Dict, List

import numpy as np
import shap
import xgboost as xgb

from ml.features import FEATURE_DESCRIPTIONS


def _class_shap_row(shap_vals: Any, class_idx: int) -> np.ndarray:
    """Normalize SHAP output across versions into a 1D feature vector for class_idx."""
    if isinstance(shap_vals, list):
        return np.asarray(shap_vals[class_idx], dtype=np.float64).ravel()
    arr = np.asarray(shap_vals, dtype=np.float64)
    if arr.ndim == 3:
        return arr[0, :, class_idx]
    if arr.ndim == 2:
        return arr[0]
    return arr.ravel()


def _global_mean_abs(shap_vals: Any) -> np.ndarray:
    """Compute average |SHAP| per feature across samples and classes."""
    if isinstance(shap_vals, list):
        stacked = np.stack([np.abs(np.asarray(v, dtype=np.float64)) for v in shap_vals], axis=-1)
        return np.mean(stacked, axis=(0, 2))
    arr = np.abs(np.asarray(shap_vals, dtype=np.float64))
    if arr.ndim == 3:
        return np.mean(arr, axis=(0, 2))
    return np.mean(arr, axis=0)


class SimpleShapExplainer:
    """Clean, fast TreeSHAP explainer for the single XGBoost classifier."""

    def __init__(
        self,
        model: xgb.XGBClassifier,
        feature_names: List[str],
        feature_to_sensor: Dict[str, str],
        sensor_meta: Dict[str, Dict[str, str]],
    ):
        self.model = model
        self.feature_names = list(feature_names)
        self.feature_to_sensor = dict(feature_to_sensor)
        self.sensor_meta = dict(sensor_meta)
        self.explainer = shap.TreeExplainer(model)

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
            X_sub = X_samples[rng.choice(n, size=max_samples, replace=False)]
        else:
            X_sub = X_samples

        mean_abs = _global_mean_abs(self.explainer.shap_values(X_sub))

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
            "note": "SHAP shows how much each sensor influenced the XGBoost model's decision, not proven physical cause.",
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
        sv = _class_shap_row(self.explainer.shap_values(x_2d), class_idx)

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

        # Build ONE concise, natural-language explanation sentence strictly from real SHAP outputs
        sentence = self._build_short_explanation(predicted_event, confidence, warning_status, top_3)

        return {
            "predicted_event": predicted_event,
            "confidence": round(float(confidence), 4),
            "warning_status": warning_status,
            "top_sensors": top_3,
            "top_features": feat_items[:bar_features_count],
            "plain_english_explanation": sentence,
            "note": "SHAP shows which sensor measurements influenced the model's prediction, not proven physical causality.",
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
