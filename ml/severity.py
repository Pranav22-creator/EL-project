"""
Transparent, reproducible Model-Derived Severity / Risk Score calculation (0 - 100).

Formula:
  Risk Score = 100 * (
      w_prob * abnormal_probability
      + w_dev * normalized_sensor_deviation
      + w_pers * persistence_factor
  )
where:
  - abnormal_probability = 1 - P(Normal) in [0, 1] from XGBoost
  - normalized_sensor_deviation in [0, 1] from causal sensor deviation features
  - persistence_factor = min(1.0, consecutive_abnormal_windows / persistence_saturation_windows)
  - weights (w_prob, w_dev, w_pers) are configurable in config.yaml and normalized to sum to 1.0

IMPORTANT DISCLAIMER:
  "Model-Derived Risk Index — Not an Operational Safety Threshold."
  These categories are project-level decision-support indicators only and do NOT represent
  oil-field safety limits, regulatory thresholds, or engineering certification.
"""

from __future__ import annotations

from typing import Any, Dict

import numpy as np


def compute_risk_score(
    abnormal_probability: float,
    sensor_deviation_score: float,
    consecutive_abnormal_windows: int,
    config: Dict[str, Any],
) -> Dict[str, Any]:
    """Compute a transparent, reproducible 0–100 model-derived risk score and category."""
    sev_cfg = config["severity"]
    weights = sev_cfg["weights"]
    w_prob = float(weights["abnormal_probability"])
    w_dev = float(weights["sensor_deviation"])
    w_pers = float(weights["temporal_persistence"])
    w_sum = w_prob + w_dev + w_pers
    if w_sum <= 0:
        w_prob, w_dev, w_pers, w_sum = 0.55, 0.25, 0.20, 1.0
    w_prob /= w_sum
    w_dev /= w_sum
    w_pers /= w_sum

    sat_windows = max(1, int(sev_cfg.get("persistence_saturation_windows", 6)))

    p_abn = float(np.clip(abnormal_probability, 0.0, 1.0))
    dev = float(np.clip(sensor_deviation_score, 0.0, 1.0))
    pers = float(np.clip(consecutive_abnormal_windows / float(sat_windows), 0.0, 1.0))

    raw_score = 100.0 * (w_prob * p_abn + w_dev * dev + w_pers * pers)
    risk_score = round(float(np.clip(raw_score, 0.0, 100.0)), 1)

    category_label = classify_risk_category(risk_score, sev_cfg["categories"])

    return {
        "risk_score": risk_score,
        "risk_category": category_label,
        "disclaimer": sev_cfg.get(
            "disclaimer", "Model-Derived Risk Index — Not an Operational Safety Threshold."
        ),
        "components": {
            "abnormal_probability_term": round(100.0 * w_prob * p_abn, 2),
            "sensor_deviation_term": round(100.0 * w_dev * dev, 2),
            "temporal_persistence_term": round(100.0 * w_pers * pers, 2),
        },
    }


def classify_risk_category(risk_score: float, categories_cfg: Dict[str, Any]) -> str:
    """Map numeric 0–100 risk score to configurable category label."""
    ordered_keys = ["low", "moderate", "high", "critical"]
    for key in ordered_keys:
        if key not in categories_cfg:
            continue
        cat = categories_cfg[key]
        if float(cat["min"]) <= risk_score <= float(cat["max"]) + 0.9999:
            return str(cat["label"])
    if risk_score <= 25:
        return "Low"
    if risk_score <= 50:
        return "Moderate"
    if risk_score <= 75:
        return "High"
    return "Critical"

