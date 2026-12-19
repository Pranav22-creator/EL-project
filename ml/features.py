"""
Step 3: Simple Statistical Feature Extraction (6 Features per Sensor).

WHAT IT DOES:
  Converts each 60-second time window of sensor readings into 6 easy-to-understand
  statistical features per sensor:
    1. mean_shift   - Average shift relative to the well's own starting baseline
    2. std          - Standard deviation (how much the sensor fluctuates in the window)
    3. min_shift    - Lowest dip relative to the well's starting baseline
    4. max_shift    - Highest spike relative to the well's starting baseline
    5. change       - Net change from the start to the end of the 60s window (last - first)
    6. deviation    - Standardized deviation from the well's recent causal baseline (-5 to +5)

WHY IT IS REQUIRED:
  Different offshore oil wells operate at different natural pressures and temperatures
  (e.g., Well A at 220 bar vs Well B at 140 bar). Measuring each sensor's shift,
  fluctuation, and deviation relative to the well's own starting baseline allows
  XGBoost to recognize abnormal patterns on completely unseen oil wells.

HOW IT WORKS:
  - Uses ONLY readings inside the current window and strictly past baseline windows
    (zero future data leakage).
  - Keeps valve/choke state sensors (ABER-*, ESTADO-*) on their natural scale since
    valve opening % and open/closed state mean the same thing across all wells.
  - Preserves genuine missing-sensor NaNs so XGBoost handles unequipped sensors naturally.

WHAT OUTPUT IT PRODUCES:
  - A compact numeric feature matrix (11 sensors x 6 features = 66 features) plus a
    direct mapping from every feature back to its physical sensor name.
"""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

FEATURE_SUFFIXES = [
    "mean_shift",
    "std",
    "min_shift",
    "max_shift",
    "change",
    "deviation",
]

FEATURE_DESCRIPTIONS = {
    "mean_shift": "Average Level Shift",
    "std": "Fluctuation (Std Dev)",
    "min_shift": "Lowest Dip",
    "max_shift": "Highest Spike",
    "change": "60s Net Change",
    "deviation": "Deviation from Baseline",
}

VALVE_PREFIXES = ("ABER-", "ESTADO-")


def get_feature_names_and_map(selected_sensors: List[str]) -> Tuple[List[str], Dict[str, str]]:
    """Return ordered list of 6 features per sensor and a feature -> sensor lookup."""
    names: List[str] = []
    f_to_s: Dict[str, str] = {}
    for sensor in selected_sensors:
        for suf in FEATURE_SUFFIXES:
            fname = f"{sensor}__{suf}"
            names.append(fname)
            f_to_s[fname] = sensor
    return names, f_to_s


def extract_simple_features(
    sensor_matrix: np.ndarray,
    selected_sensors: List[str],
    window_slices: List[Tuple[int, int]],
    baseline_windows: int = 10,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Extract 6 clean, causal statistical features per sensor across all windows.

    Returns:
      X: (num_windows, num_sensors * 6) float32 feature matrix ready for XGBoost
      sensor_dev_scores: (num_windows,) normalized [0, 1] overall sensor deviation score
                         used directly in the 0-100 Risk Score calculation.
    """
    n_win = len(window_slices)
    n_sen = len(selected_sensors)
    n_feat = len(FEATURE_SUFFIXES)

    if n_win == 0:
        return np.empty((0, n_sen * n_feat), dtype=np.float32), np.empty((0,), dtype=np.float64)

    out = np.full((n_win, n_sen, n_feat), np.nan, dtype=np.float64)
    is_valve = np.array([s.upper().startswith(VALVE_PREFIXES) for s in selected_sensors], dtype=bool)

    # Track past window averages/stds strictly causally
    past_means = np.full((n_win, n_sen), np.nan, dtype=np.float64)
    past_stds = np.full((n_win, n_sen), np.nan, dtype=np.float64)

    # Initial causal reference from the very first window's first valid reading
    s0, e0 = window_slices[0]
    blk0 = sensor_matrix[s0:e0]
    fin0 = np.isfinite(blk0)
    first_ref = np.full(n_sen, np.nan, dtype=np.float64)
    has0 = fin0.any(axis=0)
    if np.any(has0):
        idx0 = np.argmax(fin0[:, has0], axis=0)
        first_ref[has0] = blk0[idx0, np.where(has0)[0]]

    with np.errstate(all="ignore"):
        for i, (s_idx, e_idx) in enumerate(window_slices):
            raw_blk = sensor_matrix[s_idx:e_idx]
            fin = np.isfinite(raw_blk)
            cnt = fin.sum(axis=0)
            has_any = cnt > 0
            if not np.any(has_any):
                continue

            # Raw window mean & std (saved ONLY after baseline lookup to guarantee zero future leakage)
            safe_raw = np.where(fin, raw_blk, 0.0)
            r_mean = np.where(has_any, safe_raw.sum(axis=0) / np.maximum(1, cnt), np.nan)
            r_diff = np.where(fin, raw_blk - r_mean, 0.0)
            r_std = np.where(
                has_any,
                np.sqrt(np.clip((r_diff * r_diff).sum(axis=0) / np.maximum(1, cnt), 0.0, 1e18)),
                np.nan,
            )

            # Causal first finite reading inside current window i (fallback if sensor just came online)
            cur_first_ref = np.full(n_sen, np.nan, dtype=np.float64)
            cur_f_idx = np.argmax(fin[:, has_any], axis=0)
            cur_first_ref[has_any] = raw_blk[cur_f_idx, np.where(has_any)[0]]

            # Strictly causal baseline from past windows [0 : min(i, baseline_windows)]
            # Computed via masked sums (thread-safe, zero RuntimeWarnings on all-NaN sensors)
            if i == 0:
                base_mean = np.where(np.isfinite(first_ref), first_ref, cur_first_ref)
                base_scale = np.maximum(np.abs(base_mean), 1.0)
                dev_scale = np.maximum(np.abs(base_mean) * 0.01, 1e-3)
            else:
                b_end = min(i, baseline_windows)
                pm = past_means[:b_end]
                ps = past_stds[:b_end]
                pm_fin = np.isfinite(pm)
                pm_cnt = pm_fin.sum(axis=0)
                base_mean = np.where(
                    pm_cnt > 0,
                    np.where(pm_fin, pm, 0.0).sum(axis=0) / np.maximum(1, pm_cnt),
                    np.nan,
                )
                base_mean = np.where(np.isfinite(base_mean), base_mean, first_ref)
                # BUG-03 FIX: If sensor was offline earlier and just came online in window i,
                # anchor causally to its first valid reading inside window i instead of zeroing out.
                base_mean = np.where(np.isfinite(base_mean), base_mean, cur_first_ref)

                pm_diff = np.where(pm_fin, pm - base_mean[None, :], 0.0)
                inter_std = np.where(
                    pm_cnt > 0,
                    np.sqrt((pm_diff * pm_diff).sum(axis=0) / np.maximum(1, pm_cnt)),
                    0.0,
                )
                ps_fin = np.isfinite(ps)
                ps_cnt = ps_fin.sum(axis=0)
                intra_std = np.where(
                    ps_cnt > 0,
                    np.where(ps_fin, ps, 0.0).sum(axis=0) / np.maximum(1, ps_cnt),
                    0.0,
                )
                base_scale = np.maximum(np.abs(base_mean), 1.0)
                dev_scale = np.maximum.reduce(
                    [
                        inter_std,
                        intra_std,
                        np.where(np.isfinite(base_mean), np.abs(base_mean) * 0.002, 0.0),
                        np.full(n_sen, 1e-5),
                    ]
                )

            past_means[i] = r_mean
            past_stds[i] = r_std

            # Express continuous sensors as relative shift from initial well baseline; keep valve states raw
            has_base = np.isfinite(base_mean)
            norm_blk = np.where(
                is_valve[None, :],
                raw_blk,
                np.where(
                    has_base[None, :],
                    np.clip((raw_blk - base_mean[None, :]) / base_scale[None, :], -5.0, 5.0),
                    0.0,
                ),
            )

            sub_b = norm_blk[:, has_any]
            sub_f = fin[:, has_any]
            sub_n = cnt[has_any].astype(np.float64)

            safe_b = np.where(sub_f, sub_b, 0.0)
            mean_v = safe_b.sum(axis=0) / sub_n
            diff_m = np.where(sub_f, sub_b - mean_v, 0.0)
            std_v = np.sqrt(np.clip((diff_m * diff_m).sum(axis=0) / sub_n, 0.0, 1e4))
            min_v = np.where(sub_f, sub_b, np.inf).min(axis=0)
            max_v = np.where(sub_f, sub_b, -np.inf).max(axis=0)

            first_idx = np.argmax(sub_f, axis=0)
            last_idx = (raw_blk.shape[0] - 1) - np.argmax(sub_f[::-1], axis=0)
            cols = np.arange(sub_b.shape[1])
            change_v = sub_b[last_idx, cols] - sub_b[first_idx, cols]

            if i == 0:
                dev_z = np.zeros(n_sen, dtype=np.float64)
            else:
                valid_both = has_any & has_base
                dev_z = np.where(
                    valid_both,
                    np.clip((r_mean - base_mean) / dev_scale, -5.0, 5.0),
                    0.0,
                )

            out[i, has_any, 0] = mean_v
            out[i, has_any, 1] = std_v
            out[i, has_any, 2] = min_v
            out[i, has_any, 3] = max_v
            out[i, has_any, 4] = change_v
            out[i, has_any, 5] = dev_z[has_any]

    # Compute a clean [0, 1] overall sensor deviation score per window (average of top 3 deviating sensors)
    dev_matrix = np.abs(out[:, :, 5])  # (n_win, n_sen)
    dev_scores = np.zeros(n_win, dtype=np.float64)
    for i in range(n_win):
        vals = dev_matrix[i]
        vals = vals[np.isfinite(vals)]
        if len(vals) > 0:
            top3 = np.sort(vals)[-min(3, len(vals)) :]
            dev_scores[i] = float(np.clip(np.mean(top3) / 3.5, 0.0, 1.0))

    X = out.reshape(n_win, n_sen * n_feat)
    X = np.where(np.isfinite(X), np.clip(X, -1e5, 1e5), np.nan).astype(np.float32)
    return X, dev_scores
