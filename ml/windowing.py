"""
Causal time-series windowing and event-timing extraction for 3W oil-well recordings.

Converts continuous 1 Hz sensor measurements into configurable sliding windows
(default: WINDOW_SIZE = 60s, STEP_SIZE = 10s, controlled via config.yaml).
Each window uses ONLY observations up to window_end (zero future leakage).

Also extracts scientifically valid EVENT_START_TIME and lead-time eligibility
metadata from the raw 3W steady-state vs transient label sequence.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from ml.data_loader import map_raw_label
from ml.feature_engineering import extract_window_features_for_recording


def analyze_recording_event_timing(
    timestamps: pd.Series,
    raw_labels: np.ndarray,
) -> Dict[str, Any]:
    """
    Determine scientifically valid event timing for a recording.

    In 3W Dataset 2.0.0:
      - raw_label == 0: Normal operation
      - raw_label >= 100 (101..109): Transient / developing stage of event (raw_label - 100)
      - 1 <= raw_label < 100 (1..9): Steady-state / critical stage of event

    EVENT_START_TIME is defined as the first timestamp where a steady-state fault (1..9)
    begins AFTER an earlier non-steady-state period (normal 0 or transient 101..109).

    If a recording:
      - contains only Normal (0) -> not an abnormal event recording
      - starts already in steady-state fault (row 0 is 1..9) -> onset occurred before recording began
      - contains only transient labels (101..109) without reaching steady-state (1..9) ->
        critical/steady-state onset not observed in recording
    In those cases, lead_time_eligible = False with an explicit scientific explanation.
    """
    if len(raw_labels) == 0:
        return {
            "has_abnormal_event": False,
            "dominant_event_class": 0,
            "transient_start_time": None,
            "event_start_time": None,
            "lead_time_eligible": False,
            "lead_time_reason": "Recording is empty.",
        }

    abnormal_mask = raw_labels != 0
    if not np.any(abnormal_mask):
        return {
            "has_abnormal_event": False,
            "dominant_event_class": 0,
            "transient_start_time": None,
            "event_start_time": None,
            "lead_time_eligible": False,
            "lead_time_reason": "Normal-only recording (no abnormal event occurred).",
        }

    # Dominant mapped abnormal event class
    mapped_abn = np.where(raw_labels[abnormal_mask] >= 100, raw_labels[abnormal_mask] - 100, raw_labels[abnormal_mask])
    vals, counts = np.unique(mapped_abn, return_counts=True)
    dominant_event = int(vals[np.argmax(counts)])

    transient_idx = np.where(raw_labels >= 100)[0]
    steady_idx = np.where((raw_labels >= 1) & (raw_labels < 100))[0]

    transient_start_ts = (
        pd.Timestamp(timestamps.iloc[int(transient_idx[0])]).isoformat()
        if len(transient_idx) > 0
        else None
    )

    if len(steady_idx) == 0:
        return {
            "has_abnormal_event": True,
            "dominant_event_class": dominant_event,
            "transient_start_time": transient_start_ts,
            "event_start_time": None,
            "lead_time_eligible": False,
            "lead_time_reason": (
                "Recording contains transient developing behaviour (100+k) but never transitions "
                "to a labeled steady-state critical event (1..9); steady-state EVENT_START_TIME is unavailable."
            ),
        }

    first_steady = int(steady_idx[0])
    event_start_ts = pd.Timestamp(timestamps.iloc[first_steady]).isoformat()

    if first_steady == 0:
        return {
            "has_abnormal_event": True,
            "dominant_event_class": dominant_event,
            "transient_start_time": transient_start_ts,
            "event_start_time": event_start_ts,
            "lead_time_eligible": False,
            "lead_time_reason": (
                "Recording begins already in the steady-state abnormal event (no pre-event normal/transient "
                "baseline available to measure early-warning lead time)."
            ),
        }

    # Verify at least one full window exists before steady-state onset
    pre_duration = float(
        (pd.Timestamp(timestamps.iloc[first_steady]) - pd.Timestamp(timestamps.iloc[0])).total_seconds()
    )
    if pre_duration < 60.0:
        return {
            "has_abnormal_event": True,
            "dominant_event_class": dominant_event,
            "transient_start_time": transient_start_ts,
            "event_start_time": event_start_ts,
            "lead_time_eligible": False,
            "lead_time_reason": (
                f"Pre-event recording duration before steady-state onset is only {pre_duration:.1f}s "
                "(< 60s minimum window), insufficient for valid early-warning lead-time calculation."
            ),
        }

    return {
        "has_abnormal_event": True,
        "dominant_event_class": dominant_event,
        "transient_start_time": transient_start_ts,
        "event_start_time": event_start_ts,
        "lead_time_eligible": True,
        "lead_time_reason": "Valid pre-event baseline and steady-state event onset observed.",
    }


def generate_windows_for_recording(
    df_clean: pd.DataFrame,
    recording_id: str,
    well_id: str,
    selected_sensors: List[str],
    config: Dict[str, Any],
    apply_sampling_cap: bool = True,
    max_replay_windows: Optional[int] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    """
    Generate causal sliding windows and extracted features for a cleaned recording.

    Target Label Assignment Rule:
      For each causal window [window_start, window_end], the target class is assigned
      from `raw_label` at `window_end` (the most recent causal label available at prediction time).
      When `map_transient_to_event_class` is true, raw transient codes (100+k) are mapped to
      event class k while preserving `raw_label`, `is_transient`, and `is_steady_event` metadata.

    Returns:
      meta_df: window metadata (well_id, recording_id, timestamps, labels, timing)
      features_df: extracted causal feature matrix aligned row-by-row with meta_df
      timing_info: recording-level event timing metadata
    """
    win_cfg = config["windowing"]
    prep_cfg = config["preprocessing"]
    map_transient = config["dataset"].get("map_transient_to_event_class", True)

    window_sec = float(win_cfg["window_size_seconds"])
    step_sec = float(win_cfg["step_size_seconds"])
    min_valid_frac = float(win_cfg.get("min_valid_fraction", 0.5))
    min_samples_in_window = max(2, int(window_sec * min_valid_frac * 0.5))

    timestamps = df_clean["timestamp"]
    raw_labels = df_clean["raw_label"].to_numpy(dtype=np.int32)
    timing_info = analyze_recording_event_timing(timestamps, raw_labels)

    if len(df_clean) < min_samples_in_window:
        return pd.DataFrame(), pd.DataFrame(), timing_info

    # Convert timestamps to float seconds relative to recording start (precise & fast)
    t0 = pd.Timestamp(timestamps.iloc[0])
    t_sec = (timestamps - t0).dt.total_seconds().to_numpy(dtype=np.float64)
    total_dur = float(t_sec[-1])
    if total_dur < window_sec * 0.5:
        return pd.DataFrame(), pd.DataFrame(), timing_info

    # Build sliding window end-times
    # For multi-day recordings during interactive replay, adapt step stride cleanly so
    # the entire recording (Normal -> Transient -> Steady Event) is covered within <= max_replay_windows
    effective_step_sec = step_sec
    if max_replay_windows is not None and max_replay_windows > 0:
        est_windows = (total_dur - window_sec) / max(step_sec, 1.0) + 1.0
        if est_windows > max_replay_windows:
            effective_step_sec = float(np.ceil((total_dur - window_sec) / max(1, max_replay_windows - 1)))

    end_times = np.arange(window_sec, total_dur + 1e-6, effective_step_sec)
    if len(end_times) == 0:
        end_times = np.array([total_dur], dtype=np.float64)

    # Use searchsorted for O(log N) causal window slicing [t_end - window_sec, t_end]
    start_times = end_times - window_sec
    start_indices = np.searchsorted(t_sec, start_times, side="left")
    end_indices = np.searchsorted(t_sec, end_times, side="right")

    valid_slices: List[Tuple[int, int]] = []
    for s_idx, e_idx in zip(start_indices, end_indices):
        if int(e_idx - s_idx) >= min_samples_in_window:
            valid_slices.append((int(s_idx), int(e_idx)))

    if not valid_slices:
        return pd.DataFrame(), pd.DataFrame(), timing_info

    # Optional deterministic sampling cap ONLY during training/evaluation dataset build
    # (NEVER during dashboard replay mode, where apply_sampling_cap=False)
    if apply_sampling_cap:
        max_norm = int(win_cfg.get("max_windows_per_normal_recording", 180))
        max_ev = int(win_cfg.get("max_windows_per_event_recording", 400))
        if not timing_info["has_abnormal_event"]:
            if len(valid_slices) > max_norm:
                # Keep contiguous segment from start so causal rolling baseline stays intact
                valid_slices = valid_slices[:max_norm]
        else:
            if len(valid_slices) > max_ev:
                # Center contiguous window slice around first abnormal/transient transition
                # so we NEVER clip out the Normal -> Transient -> Steady-State transition!
                first_abn_row = int(np.where(raw_labels != 0)[0][0])
                # Find first window whose end_idx reaches first_abn_row
                abn_win_idx = 0
                for idx_w, (_, e_idx) in enumerate(valid_slices):
                    if e_idx - 1 >= first_abn_row:
                        abn_win_idx = idx_w
                        break
                pre_budget = min(abn_win_idx, max_ev // 3)
                slice_start = max(0, abn_win_idx - pre_budget)
                slice_end = min(len(valid_slices), slice_start + max_ev)
                slice_start = max(0, slice_end - max_ev)
                valid_slices = valid_slices[slice_start:slice_end]

    sensor_matrix = df_clean[selected_sensors].to_numpy(dtype=np.float64, copy=False)
    features_df = extract_window_features_for_recording(
        timestamps_sec=t_sec,
        sensor_matrix=sensor_matrix,
        selected_sensors=selected_sensors,
        window_slices=valid_slices,
        baseline_lookback_windows=int(prep_cfg.get("baseline_lookback_windows", 6)),
        deviation_zscore_clip=float(prep_cfg.get("deviation_zscore_clip", 6.0)),
    )

    # Build aligned window metadata
    meta_rows = []
    for w_i, (s_idx, e_idx) in enumerate(valid_slices):
        end_row = e_idx - 1
        raw_lbl = int(raw_labels[end_row])
        target_cls = map_raw_label(raw_lbl, map_transient=map_transient)
        meta_rows.append(
            {
                "recording_id": recording_id,
                "well_id": well_id,
                "window_idx": w_i,
                "window_start": pd.Timestamp(timestamps.iloc[s_idx]).isoformat(),
                "window_end": pd.Timestamp(timestamps.iloc[end_row]).isoformat(),
                "elapsed_seconds": round(float(t_sec[end_row]), 2),
                "num_samples": int(e_idx - s_idx),
                "raw_label": raw_lbl,
                "target_class": target_cls,
                "is_transient": bool(raw_lbl >= 100),
                "is_steady_event": bool(1 <= raw_lbl < 100),
                "event_start_time": timing_info["event_start_time"],
                "transient_start_time": timing_info["transient_start_time"],
                "lead_time_eligible": bool(timing_info["lead_time_eligible"]),
            }
        )

    meta_df = pd.DataFrame(meta_rows)
    return meta_df, features_df, timing_info

