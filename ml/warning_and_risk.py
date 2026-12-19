"""
Step 4: Simple 3-State Early-Warning Detection, Risk Score (0-100), and Lead Time.

WHAT IT DOES:
  Translates raw XGBoost class probabilities into:
    1. A clear 3-state Early-Warning Status: NORMAL -> WARNING -> CRITICAL
    2. A transparent Risk Score (0-100) with 4 categories (Low / Moderate / High / Critical Risk)
    3. Detection Lead Time (when the dataset provides a valid pre-event baseline and event onset)

WHY IT IS REQUIRED:
  A single predicted class label does not tell operators whether an abnormality is just
  beginning, how severe it is, or whether it is a brief glitch vs a sustained fault.

HOW IT WORKS:
  - Abnormal Event Probability = 1 - P(Normal Operation).
  - Early-Warning Status:
      * NORMAL   : Abnormal probability < warning_threshold (default 0.45)
      * WARNING  : Abnormal probability >= 0.45 (developing abnormal behaviour)
      * CRITICAL : Abnormal probability >= 0.65 for 3 or more consecutive windows
  - Risk Score (0-100):
      Risk = 50 * Abnormal Probability
           + 25 * Sensor Deviation (0-1)
           + 25 * How Long Abnormal Behaviour Continued (consecutive windows / 5, capped at 1)
  - Detection Lead Time = Steady-State Event Start Time - First Critical Warning Time
    (calculated ONLY when the recording actually captures a valid event onset).

WHAT OUTPUT IT PRODUCES:
  - Per-window status, risk score, risk category, transparent score breakdown,
    and recording-level Detection Lead Time (in seconds and minutes) where measurable.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd


def categorize_risk(score: float, categories_cfg: List[Dict[str, Any]]) -> str:
    """
    Map a 0-100 risk score into one of the four continuous risk categories:
      <= 25.0 -> Low Risk
      <= 50.0 -> Moderate Risk
      <= 75.0 -> High Risk
      >  75.0 -> Critical Risk
    Uses ordered upper bounds from config.yaml so there are zero boundary gaps (e.g. 25.1-25.9).
    """
    ordered = sorted(categories_cfg, key=lambda c: float(c["max"]))
    for cat in ordered:
        if score <= float(cat["max"]):
            return str(cat["label"])
    return str(ordered[-1]["label"]) if ordered else "Critical Risk"


def compute_simple_risk_score(
    abnormal_probability: float,
    sensor_deviation: float,
    consecutive_abnormal_windows: int,
    config: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Calculate the transparent 0-100 Risk Score:
      Risk Score = 50 * abnormal_probability + 25 * sensor_deviation + 25 * duration_factor
    """
    sev = config["severity"]
    w_prob = float(sev["weights"]["abnormal_probability"])
    w_dev = float(sev["weights"]["sensor_deviation"])
    w_dur = float(sev["weights"]["duration"])
    sat_win = max(1, int(sev.get("duration_saturation_windows", 5)))

    p_abn = float(np.clip(abnormal_probability, 0.0, 1.0))
    d_sen = float(np.clip(sensor_deviation, 0.0, 1.0))
    dur_factor = float(np.clip(consecutive_abnormal_windows / float(sat_win), 0.0, 1.0))

    prob_pts = round(w_prob * p_abn, 1)
    dev_pts = round(w_dev * d_sen, 1)
    dur_pts = round(w_dur * dur_factor, 1)
    total = round(float(np.clip(prob_pts + dev_pts + dur_pts, 0.0, 100.0)), 1)

    return {
        "risk_score": total,
        "risk_category": categorize_risk(total, sev["categories"]),
        "disclaimer": sev["disclaimer"],
        "breakdown": {
            "abnormal_probability_points": prob_pts,
            "sensor_deviation_points": dev_pts,
            "duration_points": dur_pts,
        },
    }


def evaluate_early_warning_and_risk(
    timestamps_iso: List[str],
    probs: np.ndarray,
    normal_col_idx: int,
    sensor_deviations: np.ndarray,
    config: Dict[str, Any],
    timing_info: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Run the simple 3-state Early-Warning + Risk Score tracker across all windows
    of a recording and compute Detection Lead Time where scientifically valid.
    """
    ew_cfg = config["early_warning"]
    warn_th = float(ew_cfg["warning_threshold"])
    crit_th = float(ew_cfg["critical_threshold"])
    req_consec = int(ew_cfg["consecutive_windows_for_critical"])

    consecutive_abnormal = 0
    consecutive_high = 0
    first_warning_time: Optional[str] = None
    first_warning_idx: Optional[int] = None
    first_critical_time: Optional[str] = None
    first_critical_idx: Optional[int] = None

    windows_out: List[Dict[str, Any]] = []
    for i, ts in enumerate(timestamps_iso):
        p_row = probs[i]
        p_norm = float(p_row[normal_col_idx]) if 0 <= normal_col_idx < len(p_row) else 0.0
        abn_prob = float(np.clip(1.0 - p_norm, 0.0, 1.0))
        confidence = float(np.max(p_row))

        if abn_prob >= warn_th:
            consecutive_abnormal += 1
        else:
            consecutive_abnormal = 0

        if abn_prob >= crit_th:
            consecutive_high += 1
        else:
            consecutive_high = 0

        # Record first warning timestamp independently (BUG-06 fix: never skipped on direct jump)
        if abn_prob >= warn_th and first_warning_time is None:
            first_warning_time = ts
            first_warning_idx = i

        # Simple, unmistakable 3-state status
        if consecutive_high >= req_consec:
            status = "CRITICAL"
            if first_critical_time is None:
                first_critical_time = ts
                first_critical_idx = i
        elif abn_prob >= warn_th:
            status = "WARNING"
        else:
            status = "NORMAL"

        risk = compute_simple_risk_score(
            abnormal_probability=abn_prob,
            sensor_deviation=float(sensor_deviations[i]),
            consecutive_abnormal_windows=consecutive_abnormal,
            config=config,
        )

        windows_out.append(
            {
                "window_idx": i,
                "timestamp": ts,
                "abnormal_probability": round(abn_prob, 4),
                "confidence": round(confidence, 4),
                "sensor_deviation": round(float(sensor_deviations[i]), 4),
                "consecutive_abnormal_windows": consecutive_abnormal,
                "consecutive_high_windows": consecutive_high,
                "warning_status": status,
                "risk_score": risk["risk_score"],
                "risk_category": risk["risk_category"],
                "risk_breakdown": risk["breakdown"],
                "risk_disclaimer": risk["disclaimer"],
            }
        )

    # Calculate Detection Lead Time ONLY when scientifically measurable
    has_event = bool(timing_info.get("has_abnormal_event", False))
    eligible = bool(timing_info.get("lead_time_eligible", False))
    event_start = timing_info.get("event_start_time")
    base_reason = str(timing_info.get("lead_time_reason", ""))

    # Reliable early warning = first CRITICAL trigger (persistent high abnormal probability)
    trigger_time = first_critical_time
    lead_available = False
    lead_sec: Optional[float] = None
    lead_min: Optional[float] = None
    reason = base_reason

    if not has_event:
        outcome = "FALSE_ALARM" if trigger_time is not None else "TRUE_NORMAL"
        reason = (
            "Normal-only recording: a false critical warning was raised."
            if trigger_time is not None
            else "Normal-only recording: stayed normal with no false critical warning."
        )
    elif trigger_time is None:
        outcome = "MISSED_EVENT"
        reason = "Model did not trigger a persistent CRITICAL warning for this recording."
    elif eligible and event_start is not None:
        lt = float((pd.Timestamp(event_start) - pd.Timestamp(trigger_time)).total_seconds())
        lead_available = True
        lead_sec = round(lt, 1)
        lead_min = round(lt / 60.0, 2)
        if lt >= 0:
            outcome = "EARLY_DETECTED"
            reason = f"Persistent warning triggered {lead_min:.2f} min ({lead_sec:.0f}s) before steady-state event onset."
        else:
            outcome = "LATE_DETECTED"
            reason = f"Persistent warning triggered {abs(lead_min):.2f} min after steady-state event onset."
    else:
        outcome = "DETECTED_NO_LEAD_TIME"
        reason = f"Event detected at {trigger_time}, but lead time cannot be measured: {base_reason}"

    return {
        "windows": windows_out,
        "first_warning_time": first_warning_time,
        "first_warning_idx": first_warning_idx,
        "first_critical_time": first_critical_time,
        "first_critical_idx": first_critical_idx,
        "event_start_time": event_start,
        "transient_start_time": timing_info.get("transient_start_time"),
        "lead_time_available": lead_available,
        "lead_time_seconds": lead_sec,
        "lead_time_minutes": lead_min,
        "lead_time_reason": reason,
        "outcome": outcome,
    }
