"""
SHAP Explainability and Sensor-Level Interpretation for XGBoost predictions.

Provides:
  1. Global SHAP feature importance and sensor-level importance across evaluation windows
  2. Local SHAP explanation for any individual prediction (exact TreeExplainer)
  3. Automatic mapping of engineered features (e.g., P-TPT__slope) back to physical sensors (P-TPT)
  4. Dynamic plain-language explanation derived strictly from real SHAP values

SCIENTIFIC NOTE:
  SHAP values measure feature contribution to the XGBoost model output; they do NOT
  establish physical causality in the oil-well reservoir or production tubing.
"""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

import numpy as np
import shap
import xgboost as xgb


def _extract_class_shap_2d(shap_values: Any, class_idx: int) -> np.ndarray:
    """
    Normalize SHAP output across shap versions into a 2D array (n_samples, n_features)
    for a specific target class index.
    """
    if isinstance(shap_values, list):
        arr = np.asarray(shap_values[class_idx], dtype=np.float64)
        return arr if arr.ndim == 2 else arr.reshape(1, -1)

    arr = np.asarray(shap_values, dtype=np.float64)
    if arr.ndim == 3:
        # Shape (n_samples, n_features, n_classes)
        return arr[:, :, class_idx]
    if arr.ndim == 2:
        # Binary or already (n_samples, n_features)
        return arr
    return arr.reshape(1, -1)


def _extract_global_mean_abs(shap_values: Any) -> np.ndarray:
    """Compute global mean |SHAP| per feature across samples and classes."""
    if isinstance(shap_values, list):
        stacked = np.stack([np.abs(np.asarray(v, dtype=np.float64)) for v in shap_values], axis=-1)
        return np.mean(stacked, axis=(0, 2))
    arr = np.abs(np.asarray(shap_values, dtype=np.float64))
    if arr.ndim == 3:
        return np.mean(arr, axis=(0, 2))
    if arr.ndim == 2:
        return np.mean(arr, axis=0)
    return arr


class ShapExplainerService:
    """Fast TreeSHAP explainer for the trained XGBoost multiclass classifier."""

    def __init__(
        self,
        model: xgb.XGBClassifier,
        feature_names: List[str],
        feature_to_sensor: Dict[str, str],
    ):
        self.model = model
        self.feature_names = list(feature_names)
        self.feature_to_sensor = dict(feature_to_sensor)
        self.explainer = shap.TreeExplainer(model)

    def compute_global_importance(
        self,
        X_samples: np.ndarray,
        max_samples: int = 1500,
        random_seed: int = 42,
    ) -> Dict[str, Any]:
        """Compute global feature-level and sensor-level SHAP importance."""
        n = len(X_samples)
        if n == 0:
            return {"feature_importance": [], "sensor_importance": [], "samples_used": 0}

        if n > max_samples:
            rng = np.random.default_rng(random_seed)
            idx = rng.choice(n, size=max_samples, replace=False)
            X_sub = X_samples[idx]
        else:
            X_sub = X_samples

        sv = self.explainer.shap_values(X_sub)
        mean_abs = _extract_global_mean_abs(sv)

        # Feature-level ranking
        feat_items = []
        for i, fname in enumerate(self.feature_names):
            feat_items.append(
                {
                    "feature": fname,
                    "sensor": self.feature_to_sensor.get(fname, fname.split("__")[0]),
                    "metric": fname.split("__")[1] if "__" in fname else fname,
                    "mean_abs_shap": round(float(mean_abs[i]), 6),
                }
            )
        feat_items.sort(key=lambda x: x["mean_abs_shap"], reverse=True)

        # Sensor-level aggregated importance (sum of mean |SHAP| for each physical sensor)
        sensor_totals: Dict[str, float] = {}
        sensor_top_feat: Dict[str, Tuple[str, float]] = {}
        for item in feat_items:
            s = item["sensor"]
            val = item["mean_abs_shap"]
            sensor_totals[s] = sensor_totals.get(s, 0.0) + val
            if s not in sensor_top_feat or val > sensor_top_feat[s][1]:
                sensor_top_feat[s] = (item["feature"], val)

        total_sum = sum(sensor_totals.values()) or 1.0
        sensor_items = [
            {
                "sensor": s,
                "mean_abs_shap": round(float(val), 6),
                "relative_share_pct": round(100.0 * float(val) / total_sum, 2),
                "top_feature": sensor_top_feat[s][0],
            }
            for s, val in sorted(sensor_totals.items(), key=lambda kv: kv[1], reverse=True)
        ]

        return {
            "samples_used": int(len(X_sub)),
            "feature_importance": feat_items,
            "sensor_importance": sensor_items,
            "scientific_note": (
                "Global SHAP values represent average magnitude of each feature's contribution "
                "to XGBoost log-odds predictions, not physical causality."
            ),
        }

    def explain_single_prediction(
        self,
        X_row: np.ndarray,
        class_idx: int,
        predicted_event_name: str,
        confidence: float,
        top_k_features: int = 10,
        top_k_sensors: int = 6,
    ) -> Dict[str, Any]:
        """
        Compute exact local TreeSHAP explanation for one window and aggregate
        engineered features back to their physical sensors.
        """
        x_2d = np.asarray(X_row, dtype=np.float32).reshape(1, -1)
        sv_raw = self.explainer.shap_values(x_2d)
        sv_cls = _extract_class_shap_2d(sv_raw, class_idx)[0]

        # Base value for the predicted class
        exp_val = self.explainer.expected_value
        if isinstance(exp_val, (list, np.ndarray)):
            base_val = float(np.asarray(exp_val).ravel()[class_idx])
        else:
            base_val = float(exp_val)

        # Feature-level contributions
        feature_contribs = []
        sensor_net: Dict[str, float] = {}
        sensor_abs: Dict[str, float] = {}
        sensor_driver: Dict[str, Tuple[str, float]] = {}

        for i, fname in enumerate(self.feature_names):
            val = float(sv_cls[i])
            fval = float(x_2d[0, i])
            sensor = self.feature_to_sensor.get(fname, fname.split("__")[0])
            metric = fname.split("__")[1] if "__" in fname else fname

            feature_contribs.append(
                {
                    "feature": fname,
                    "sensor": sensor,
                    "metric": metric,
                    "feature_value": None if not np.isfinite(fval) else round(fval, 4),
                    "shap_value": round(val, 5),
                    "abs_shap": round(abs(val), 5),
                    "direction": "positive" if val >= 0 else "negative",
                }
            )

            sensor_net[sensor] = sensor_net.get(sensor, 0.0) + val
            sensor_abs[sensor] = sensor_abs.get(sensor, 0.0) + abs(val)
            if sensor not in sensor_driver or abs(val) > abs(sensor_driver[sensor][1]):
                sensor_driver[sensor] = (fname, val)

        feature_contribs.sort(key=lambda x: x["abs_shap"], reverse=True)
        top_features = feature_contribs[:top_k_features]

        # Sensor-level aggregated contributions
        sensor_contribs = []
        for s in sensor_net:
            net_v = sensor_net[s]
            abs_v = sensor_abs[s]
            drv_feat, drv_val = sensor_driver[s]
            sensor_contribs.append(
                {
                    "sensor": s,
                    "net_shap": round(float(net_v), 5),
                    "abs_shap": round(float(abs_v), 5),
                    "direction": "positive" if net_v >= 0 else "negative",
                    "primary_feature": drv_feat,
                    "primary_metric": drv_feat.split("__")[1] if "__" in drv_feat else drv_feat,
                    "primary_feature_shap": round(float(drv_val), 5),
                }
            )
        sensor_contribs.sort(key=lambda x: x["abs_shap"], reverse=True)
        top_sensors = sensor_contribs[:top_k_sensors]

        # Build dynamic plain-language explanation from actual SHAP outputs
        summary_text = _build_plain_language_explanation(
            predicted_event_name=predicted_event_name,
            confidence=confidence,
            top_sensors=top_sensors,
        )

        return {
            "predicted_event": predicted_event_name,
            "confidence": round(float(confidence), 4),
            "base_value": round(base_val, 5),
            "top_features": top_features,
            "top_sensors": top_sensors,
            "plain_language_explanation": summary_text,
            "scientific_note": (
                "SHAP quantifies each sensor feature's contribution to the XGBoost model prediction; "
                "it indicates model attribution, not proven physical causality."
            ),
        }


def _build_plain_language_explanation(
    predicted_event_name: str,
    confidence: float,
    top_sensors: List[Dict[str, Any]],
) -> str:
    """Generate a factual, non-hardcoded explanation strictly from actual SHAP outputs."""
    if not top_sensors:
        return (
            f"The model predicted {predicted_event_name} ({confidence * 100:.1f}% confidence), "
            "but no significant sensor feature contributions were available."
        )

    pos_sensors = [s for s in top_sensors if s["direction"] == "positive"][:2]
    neg_sensors = [s for s in top_sensors if s["direction"] == "negative"][:1]

    parts = [
        f"The current prediction of {predicted_event_name} ({confidence * 100:.1f}% confidence) "
        "is primarily influenced by "
    ]

    if pos_sensors:
        pos_desc = " and ".join(
            f"{s['sensor']} ({s['primary_metric']} behaviour, +{s['net_shap']:.3f} model contribution)"
            for s in pos_sensors
        )
        parts.append(f"supporting changes in {pos_desc}")
    else:
        top_s = top_sensors[0]
        parts.append(f"variations in {top_s['sensor']} ({top_s['primary_metric']})")

    if neg_sensors:
        ns = neg_sensors[0]
        parts.append(
            f", partially offset by {ns['sensor']} ({ns['net_shap']:.3f} opposing contribution)"
        )

    parts.append(".")
    return "".join(parts)

