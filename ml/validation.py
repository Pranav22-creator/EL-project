"""
Fast, causal data validation and per-recording cleaning for 3W Dataset 2.0.0.

Performs:
  - Timestamp parsing, sorting, duplicate timestamp removal
  - Infinite / invalid numeric value handling
  - Missing-value analysis & causal-only forward fill (no future leakage)
  - Temporal consistency checks (gaps, sampling cadence)
  - Class-label validation (never fabricates labels)
  - Explicit logging of every validation decision
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger("validation")


def validate_and_clean_recording(
    df: pd.DataFrame,
    selected_sensors: List[str],
    timestamp_col: str,
    label_col: str,
    ffill_limit: int = 60,
    expected_dt: float = 1.0,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Validate and causally clean a single oil-well time-series recording.
    Strictly causal (no backward fill, no global/future imputation).
    """
    raw_rows = len(df)
    log: Dict[str, Any] = {
        "raw_rows": raw_rows,
        "dropped_invalid_timestamps": 0,
        "reordered_timestamps": False,
        "dropped_duplicate_timestamps": 0,
        "dropped_missing_labels": 0,
        "infinite_values_replaced": 0,
        "temporal_gaps_over_10s": 0,
        "max_temporal_gap_seconds": 0.0,
        "median_sampling_seconds": None,
        "clean_rows": 0,
        "retained_fraction": 0.0,
    }

    if raw_rows == 0:
        return pd.DataFrame(), log

    ts_raw = df[timestamp_col]
    if pd.api.types.is_datetime64_any_dtype(ts_raw):
        ts = ts_raw
    else:
        ts = pd.to_datetime(ts_raw, errors="coerce")

    valid_ts_mask = ts.notna().to_numpy()
    log["dropped_invalid_timestamps"] = int((~valid_ts_mask).sum())

    lbl_raw = df[label_col]
    if pd.api.types.is_numeric_dtype(lbl_raw):
        lbl_num = lbl_raw.to_numpy(dtype=np.float64, copy=False)
    else:
        lbl_num = pd.to_numeric(lbl_raw, errors="coerce").to_numpy(dtype=np.float64, copy=False)

    valid_lbl_mask = np.isfinite(lbl_num)
    keep_mask = valid_ts_mask & valid_lbl_mask
    log["dropped_missing_labels"] = int((valid_ts_mask & ~valid_lbl_mask).sum())

    if not np.any(keep_mask):
        return pd.DataFrame(), log

    data_dict: Dict[str, Any] = {
        "timestamp": ts.iloc[keep_mask].reset_index(drop=True),
        "raw_label": lbl_num[keep_mask].astype(np.int32),
    }

    for col in selected_sensors:
        if col in df.columns:
            s_col = df[col]
            if pd.api.types.is_numeric_dtype(s_col):
                vals = s_col.to_numpy(dtype=np.float64, copy=True)[keep_mask]
            else:
                vals = pd.to_numeric(s_col, errors="coerce").to_numpy(dtype=np.float64, copy=True)[keep_mask]
            inf_mask = np.isinf(vals)
            inf_cnt = int(inf_mask.sum())
            if inf_cnt > 0:
                log["infinite_values_replaced"] += inf_cnt
                vals[inf_mask] = np.nan
            data_dict[col] = vals
        else:
            data_dict[col] = np.full(int(keep_mask.sum()), np.nan, dtype=np.float64)

    work = pd.DataFrame(data_dict)

    # Sort chronologically if needed
    if not work["timestamp"].is_monotonic_increasing:
        log["reordered_timestamps"] = True
        work = work.sort_values("timestamp", kind="mergesort").reset_index(drop=True)

    # Remove duplicate timestamps (keep first causal observation)
    dup_mask = work["timestamp"].duplicated(keep="first")
    dup_cnt = int(dup_mask.sum())
    log["dropped_duplicate_timestamps"] = dup_cnt
    if dup_cnt > 0:
        work = work.loc[~dup_mask].reset_index(drop=True)

    if len(work) == 0:
        return work, log

    # Temporal consistency checks
    if len(work) >= 2:
        diffs = work["timestamp"].diff().dt.total_seconds().to_numpy(dtype=np.float64)[1:]
        pos_diffs = diffs[diffs > 0]
        if len(pos_diffs) > 0:
            log["median_sampling_seconds"] = round(float(np.median(pos_diffs)), 4)
            log["max_temporal_gap_seconds"] = round(float(np.max(pos_diffs)), 2)
            log["temporal_gaps_over_10s"] = int(np.sum(pos_diffs > max(10.0, 10.0 * expected_dt)))

    # Causal-only short-horizon forward fill
    if ffill_limit > 0:
        work[selected_sensors] = work[selected_sensors].ffill(limit=ffill_limit)

    log["clean_rows"] = len(work)
    log["retained_fraction"] = round(len(work) / raw_rows, 4) if raw_rows > 0 else 0.0
    return work, log
