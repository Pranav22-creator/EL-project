"""
Configurable consecutive-window Early-Warning Detection and Detection Lead Time module.

Uses ONLY XGBoost class probabilities, prediction confidence, and temporal persistence
across consecutive causal windows (NO secondary anomaly-detection ML model).

Distinguishes clearly between:
  - MODEL CONFIDENCE: max class probability from XGBoost
  - ABNORMAL PROBABILITY: 1 - P(Normal)
  - WARNING STATUS: NORMAL -> DEVELOPING -> EARLY WARNING -> CRITICAL
  - DETECTION LEAD TIME: EVENT_START_TIME - FIRST_RELIABLE_WARNING_TIME (computed ONLY
    when scientifically valid pre-event baseline and steady-state onset exist)
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd


def evaluate_recording_early_warning(
    timestamps_iso: List[str],
    probs: np.ndarray,
    pred_class_ids: np.ndarray,
    normal_class_col: int,
    sensor_deviations: np.ndarray,
    config: Dict[str, Any],
    timing_info: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Run causal consecutive-window early-warning state machine over a single recording.

    Args:
      timestamps_iso: list of window_end ISO timestamps (length N)
      probs: (N, C) XGBoost class probability matrix
      pred_class_ids: (N,) predicted original 3W class IDs (0 = Normal, 1..9 = events)
      normal_class_col: column index in `probs` corresponding to class 0 (Normal)
      sensor_deviations: (N,) normalized [0, 1] causal sensor deviation scores
      config: loaded config.yaml dictionary
      timing_info: recording timing metadata (event_start_time, lead_time_eligible, etc.)

    Returns:
      Dictionary containing per-window early-warning states and recording-level lead time.
    """
    ew_cfg = config["early_warning"]
    dev_thresh = float(ew_cfg["developing_probability_threshold"])
    warn_thresh = float(ew_cfg["warning_probability_threshold"])
    crit_thresh = float(ew_cfg["critical_probability_threshold"])
    min_ev_conf = float(ew_cfg.get("min_event_confidence", 0.40))
    persistence_req = int(ew_cfg["persistence_windows"])

    n = len(timestamps_iso)
    if n == 0:
        return {
            "windows": [],
            "first_reliable_warning_time": None,
            "first_reliable_warning_window_idx": None,
            "event_start_time": timing_info.get("event_start_time"),
            "transient_start_time": timing_info.get("transient_start_time"),
            "lead_time_available": False,
            "lead_time_seconds": None,
            "lead_time_minutes": None,
            "lead_time_reason": "No valid time windows in recording.",
            "outcome": "NO_WINDOWS",
            "num_warning_windows": 0,
            "max_abnormal_probability": 0.0,
        }

    consecutive_warn_count = 0
    consecutive_abn_count = 0
    first_reliable_warning_time: Optional[str] = None
    first_reliable_warning_idx: Optional[int] = None
    window_states: List[Dict[str, Any]] = []

    for i in range(n):
        p_row = probs[i]
        p_normal = float(p_row[normal_class_col]) if 0 <= normal_class_col < len(p_row) else 0.0
        abnormal_prob = float(np.clip(1.0 - p_normal, 0.0, 1.0))
        model_confidence = float(np.max(p_row))
        pred_cls = int(pred_class_ids[i])

        # Best abnormal class probability (excluding Normal column)
        if len(p_row) > 1 and 0 <= normal_class_col < len(p_row):
            abn_probs = np.delete(p_row, normal_class_col)
            top_abn_conf = float(np.max(abn_probs))
        else:
            top_abn_conf = abnormal_prob

        # Update consecutive counters
        if abnormal_prob >= dev_thresh:
            consecutive_abn_count += 1
        else:
            consecutive_abn_count = 0

        meets_warning_criteria = (abnormal_prob >= warn_thresh) and (top_abn_conf >= min_ev_conf)
        if meets_warning_criteria:
            consecutive_warn_count += 1
        else:
            consecutive_warn_count = 0

        # Determine causal warning status (never trigger reliable warning from 1 isolated spike)
        if consecutive_warn_count >= persistence_req:
            if abnormal_prob >= crit_thresh:
                status = "CRITICAL"
            else:
                status = "EARLY WARNING"
            if first_reliable_warning_time is None:
                first_reliable_warning_time = timestamps_iso[i]
                first_reliable_warning_idx = i
        elif abnormal_prob >= dev_thresh:
            status = "DEVELOPING"
        else:
            status = "NORMAL"

        window_states.append(
            {
                "window_idx": i,
                "timestamp": timestamps_iso[i],
                "abnormal_probability": round(abnormal_prob, 4),
                "model_confidence": round(model_confidence, 4),
                "top_abnormal_confidence": round(top_abn_conf, 4),
                "predicted_class_id": pred_cls,
                "consecutive_abnormal_windows": consecutive_abn_count,
                "consecutive_warning_windows": consecutive_warn_count,
                "warning_status": status,
                "is_reliable_warning": status in ("EARLY WARNING", "CRITICAL"),
                "sensor_deviation_score": round(float(sensor_deviations[i]), 4),
            }
        )

    # Calculate Detection Lead Time ONLY where scientifically valid
    has_event = bool(timing_info.get("has_abnormal_event", False))
    event_start_time = timing_info.get("event_start_time")
    transient_start_time = timing_info.get("transient_start_time")
    eligible = bool(timing_info.get("lead_time_eligible", False))
    base_reason = str(timing_info.get("lead_time_reason", ""))

    lead_time_available = False
    lead_time_seconds: Optional[float] = None
    lead_time_minutes: Optional[float] = None
    lead_time_reason = base_reason

    if not has_event:
        if first_reliable_warning_time is not None:
            outcome = "FALSE_ALARM"
            lead_time_reason = "Normal-only recording: reliable warning issued when no abnormal event occurred."
        else:
            outcome = "TRUE_NORMAL"
            lead_time_reason = "Normal-only recording: no abnormal event occurred and no false warning issued."
    else:
        if first_reliable_warning_time is None:
            outcome = "MISSED_EVENT"
            lead_time_reason = "Model did not trigger a reliable warning for this abnormal event recording."
        elif eligible and event_start_time is not None:
            t_event = pd.Timestamp(event_start_time)
            t_warn = pd.Timestamp(first_reliable_warning_time)
            lt_sec = float((t_event - t_warn).total_seconds())
            lead_time_available = True
            lead_time_seconds = round(lt_sec, 2)
            lead_time_minutes = round(lt_sec / 60.0, 2)
            if lt_sec >= 0.0:
                outcome = "EARLY_DETECTED"
                lead_time_reason = (
                    f"Reliable early warning issued {lead_time_seconds:.1f}s ({lead_time_minutes:.2f} min) "
                    "prior to steady-state event onset."
                )
            else:
                outcome = "LATE_DETECTED"
                lead_time_reason = (
                    f"Reliable warning issued {abs(lead_time_seconds):.1f}s ({abs(lead_time_minutes):.2f} min) "
                    "after steady-state event onset."
                )
        else:
            outcome = "DETECTED_NO_LEAD_TIME"
            lead_time_reason = (
                f"Event detected (warning at {first_reliable_warning_time}), but valid lead time is "
                f"unavailable: {base_reason}"
            )

    return {
        "windows": window_states,
        "first_reliable_warning_time": first_reliable_warning_time,
        "first_reliable_warning_window_idx": first_reliable_warning_idx,
        "event_start_time": event_start_time,
        "transient_start_time": transient_start_time,
        "lead_time_available": lead_time_available,
        "lead_time_seconds": lead_time_seconds,
        "lead_time_minutes": lead_time_minutes,
        "lead_time_reason": lead_time_reason,
        "outcome": outcome,
        "num_warning_windows": sum(1 for w in window_states if w["is_reliable_warning"]),
        "max_abnormal_probability": round(
            float(max(w["abnormal_probability"] for w in window_states)), 4
        ),
    }

