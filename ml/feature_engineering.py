"""
Fast, vectorized, well-invariant causal time-series feature extraction and sensor mapping.

Extracts statistical, temporal, and causal baseline-deviation features for every
available sensor within each time window. Explicitly maps every engineered feature
back to its original physical sensor for explainability and dashboard display.

CROSS-WELL GENERALIZATION DESIGN (Strictly Causal):
  Continuous process sensors (pressures P-*, temperatures T-*, flow Q*) have strongly
  well-specific operating baselines (e.g., Well A at 220 bar vs Well B at 140 bar).
  To prevent XGBoost from memorizing well identity rather than fault dynamics, continuous
  sensors are causally baseline-normalized relative to the recording's own initial causal
  reference (first window mean for windows >= 1; initial sample for window 0) before
  computing statistical, temporal, and deviation features. Discrete/percentage actuator
  and valve-state sensors (ESTADO-*, ABER-*) retain their physical well-invariant scale.
  ZERO future observations are ever used.
"""

from __future__ import annotations

import warnings
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

# Feature suffixes generated per sensor (statistical + temporal + causal deviation)
PER_SENSOR_STAT_TEMPORAL_FEATURES = [
    "mean",
    "median",
    "std",
    "var",
    "min",
    "max",
    "range",
    "first",
    "last",
    "abs_change",
    "pct_change",
    "rate_of_change",
    "slope",
    "step_variability",
    "missing_frac",
]

PER_SENSOR_DEVIATION_FEATURES = [
    "dev_from_baseline",
    "norm_dev",
    "dev_persistence",
]

# Valve/choke state sensors whose absolute levels (0/1 or % open) are physically well-invariant
WELL_INVARIANT_LEVEL_PREFIXES = ("ESTADO-", "ABER-")


def is_well_invariant_level_sensor(sensor_name: str) -> bool:
    upper = sensor_name.upper()
    return any(upper.startswith(p) for p in WELL_INVARIANT_LEVEL_PREFIXES)


def get_feature_names_and_sensor_map(
    selected_sensors: List[str],
) -> Tuple[List[str], Dict[str, str]]:
    """Return ordered list of engineered feature names and feature -> sensor mapping."""
    feature_names: List[str] = []
    feature_to_sensor: Dict[str, str] = {}
    all_suffixes = PER_SENSOR_STAT_TEMPORAL_FEATURES + PER_SENSOR_DEVIATION_FEATURES
    for sensor in selected_sensors:
        for suffix in all_suffixes:
            fname = f"{sensor}__{suffix}"
            feature_names.append(fname)
            feature_to_sensor[fname] = sensor
    return feature_names, feature_to_sensor


def extract_window_features_for_recording(
    timestamps_sec: np.ndarray,
    sensor_matrix: np.ndarray,
    selected_sensors: List[str],
    window_slices: List[Tuple[int, int]],
    baseline_lookback_windows: int = 6,
    deviation_zscore_clip: float = 6.0,
) -> pd.DataFrame:
    """
    Vectorized extraction of well-invariant statistical, temporal, and causal deviation
    features across all sensors simultaneously for all windows of a single recording.

    STRICT CAUSALITY:
      - Within each window [start_idx:end_idx], only samples inside that window are used.
      - Continuous sensor causal reference `ref_level` for window 0 uses only sample `s_idx`
        (first sample of window 0); for windows >= 1, it uses only strictly past initial
        windows [0 : min(w_i, anchor_k)].
      - NEVER uses future windows or global recording statistics.
    """
    n_windows = len(window_slices)
    n_sensors = len(selected_sensors)
    feature_names, _ = get_feature_names_and_sensor_map(selected_sensors)

    if n_windows == 0:
        return pd.DataFrame(columns=feature_names)

    n_per_sensor = len(PER_SENSOR_STAT_TEMPORAL_FEATURES) + len(PER_SENSOR_DEVIATION_FEATURES)
    feat_3d = np.full((n_windows, n_sensors, n_per_sensor), np.nan, dtype=np.float64)

    keep_raw_level = np.array(
        [is_well_invariant_level_sensor(s) for s in selected_sensors], dtype=bool
    )
    k = max(1, int(baseline_lookback_windows))
    anchor_k = max(k, 10)
    clip_val = float(deviation_zscore_clip)

    # Track causal raw window means and stds for well-invariant causal normalization
    raw_win_means = np.full((n_windows, n_sensors), np.nan, dtype=np.float64)
    raw_win_stds = np.full((n_windows, n_sensors), np.nan, dtype=np.float64)
    norm_devs = np.zeros((n_windows, n_sensors), dtype=np.float64)

    with warnings.catch_warnings(), np.errstate(all="ignore"):
        warnings.simplefilter("ignore", RuntimeWarning)

        # First pass: compute causal reference levels strictly from past windows
        # For window 0, reference is the first finite sample inside window 0 (strictly causal).
        first_s0, first_e0 = window_slices[0]
        first_block = sensor_matrix[first_s0:first_e0]
        first_finite = np.isfinite(first_block)
        has_first = first_finite.any(axis=0)
        first_sample_ref = np.full(n_sensors, np.nan, dtype=np.float64)
        if np.any(has_first):
            f_idx = np.argmax(first_finite[:, has_first], axis=0)
            first_sample_ref[has_first] = first_block[f_idx, np.where(has_first)[0]]

        for w_i, (s_idx, e_idx) in enumerate(window_slices):
            raw_block = sensor_matrix[s_idx:e_idx]  # (L, S)
            t_win = timestamps_sec[s_idx:e_idx]
            w_len = raw_block.shape[0]
            duration = float(t_win[-1] - t_win[0]) if w_len >= 2 else 0.0
            t_rel = t_win - t_win[0] if w_len > 0 else t_win

            finite = np.isfinite(raw_block)
            n_valid = finite.sum(axis=0)
            missing_frac = 1.0 - (n_valid / max(1, w_len))
            feat_3d[w_i, :, 14] = missing_frac

            has_any = n_valid > 0
            if not np.any(has_any):
                continue

            # Compute raw window mean/std (stored for FUTURE windows' causal baseline only)
            safe_raw = np.where(finite, raw_block, 0.0)
            raw_mean = np.where(has_any, safe_raw.sum(axis=0) / np.maximum(1, n_valid), np.nan)
            raw_diff = np.where(finite, raw_block - raw_mean, 0.0)
            raw_std = np.where(
                has_any,
                np.sqrt(np.clip((raw_diff * raw_diff).sum(axis=0) / np.maximum(1, n_valid), 0.0, 1e18)),
                np.nan,
            )

            # Determine strictly causal baseline from PAST windows [0 : min(w_i, anchor_k)]
            if w_i == 0:
                base_mean = first_sample_ref.copy()
                base_scale = np.maximum(np.abs(base_mean) * 1e-2, 1.0)
                dev_scale = np.maximum(np.abs(base_mean) * 1e-3, 1e-3)
            else:
                b_end = min(w_i, anchor_k)
                pm = raw_win_means[:b_end]
                ps = raw_win_stds[:b_end]
                base_mean = np.nanmean(pm, axis=0)
                # Fallback to first finite sample if sensor only came online at window w_i
                missing_base = ~np.isfinite(base_mean)
                if np.any(missing_base):
                    base_mean = np.where(missing_base, first_sample_ref, base_mean)
                inter_std = np.nanstd(pm, axis=0)
                intra_std = np.nanmean(ps, axis=0)
                base_scale = np.maximum(np.abs(base_mean), 1.0)
                dev_scale = np.maximum.reduce(
                    [
                        np.where(np.isfinite(inter_std), inter_std, 0.0),
                        np.where(np.isfinite(intra_std), intra_std, 0.0),
                        np.where(np.isfinite(base_mean), np.abs(base_mean) * 1e-3, 0.0),
                        np.full(n_sensors, 1e-6),
                    ]
                )

            # Record current raw mean/std AFTER computing baseline for window w_i (strict causality!)
            raw_win_means[w_i] = raw_mean
            raw_win_stds[w_i] = raw_std

            # Build well-invariant block:
            #   - Valve/choke state sensors (ESTADO-*, ABER-*): raw physical value
            #   - Continuous P/T/Q sensors: causal relative deviation (x - base_mean) / max(|base_mean|, 1.0)
            #     expressed in percentage-like dimensionless units (clipped to [-10, 10])
            has_base = np.isfinite(base_mean)
            rel_block = np.where(
                keep_raw_level[None, :],
                raw_block,
                np.where(
                    has_base[None, :],
                    np.clip((raw_block - base_mean[None, :]) / base_scale[None, :], -10.0, 10.0),
                    0.0,
                ),
            )

            sub_b = rel_block[:, has_any]
            sub_f = finite[:, has_any]
            sub_n = n_valid[has_any].astype(np.float64)

            safe_b = np.where(sub_f, sub_b, 0.0)
            mean_v = safe_b.sum(axis=0) / sub_n
            diff_mean = np.where(sub_f, sub_b - mean_v, 0.0)
            var_v = np.clip((diff_mean * diff_mean).sum(axis=0) / sub_n, 0.0, 1e6)
            std_v = np.sqrt(var_v)

            min_v = np.where(sub_f, sub_b, np.inf).min(axis=0)
            max_v = np.where(sub_f, sub_b, -np.inf).max(axis=0)
            rng_v = max_v - min_v
            med_v = np.nanmedian(sub_b, axis=0)

            first_idx = np.argmax(sub_f, axis=0)
            last_idx = (w_len - 1) - np.argmax(sub_f[::-1], axis=0)
            col_arange = np.arange(sub_b.shape[1])
            first_v = sub_b[first_idx, col_arange]
            last_v = sub_b[last_idx, col_arange]
            abs_chg = last_v - first_v

            # Percentage change on raw signal (well-invariant)
            raw_sub = raw_block[:, has_any]
            raw_first = raw_sub[first_idx, col_arange]
            raw_last = raw_sub[last_idx, col_arange]
            denom_pct = np.abs(raw_first)
            pct_chg = np.where(
                denom_pct > 1e-6, np.clip((raw_last - raw_first) / denom_pct, -10.0, 10.0), 0.0
            )
            rate_chg = abs_chg / duration if duration > 1e-6 else np.zeros_like(abs_chg)

            # OLS linear slope on well-invariant signal
            t_mat = np.where(sub_f, t_rel[:, None], 0.0)
            t_mean = t_mat.sum(axis=0) / sub_n
            dt = np.where(sub_f, t_rel[:, None] - t_mean, 0.0)
            denom_t = (dt * dt).sum(axis=0)
            numer_t = (dt * diff_mean).sum(axis=0)
            slope_v = np.where((sub_n >= 2) & (denom_t > 1e-12), numer_t / denom_t, 0.0)

            # Step-to-step mean absolute variability
            if w_len >= 2:
                diffs = np.abs(np.diff(sub_b, axis=0))
                valid_diffs = sub_f[1:] & sub_f[:-1]
                diff_cnt = valid_diffs.sum(axis=0)
                step_var = np.where(
                    diff_cnt > 0,
                    np.where(valid_diffs, diffs, 0.0).sum(axis=0) / np.maximum(1, diff_cnt),
                    0.0,
                )
            else:
                step_var = np.zeros_like(mean_v)

            feat_3d[w_i, has_any, 0] = mean_v
            feat_3d[w_i, has_any, 1] = med_v
            feat_3d[w_i, has_any, 2] = std_v
            feat_3d[w_i, has_any, 3] = var_v
            feat_3d[w_i, has_any, 4] = min_v
            feat_3d[w_i, has_any, 5] = max_v
            feat_3d[w_i, has_any, 6] = rng_v
            feat_3d[w_i, has_any, 7] = first_v
            feat_3d[w_i, has_any, 8] = last_v
            feat_3d[w_i, has_any, 9] = abs_chg
            feat_3d[w_i, has_any, 10] = pct_chg
            feat_3d[w_i, has_any, 11] = rate_chg
            feat_3d[w_i, has_any, 12] = slope_v
            feat_3d[w_i, has_any, 13] = step_var

            # Causal deviation features
            if w_i == 0:
                rel_dev = np.zeros(n_sensors, dtype=np.float64)
                nd = np.zeros(n_sensors, dtype=np.float64)
            else:
                valid_both = has_any & has_base
                raw_dev = np.where(valid_both, raw_mean - base_mean, 0.0)
                rel_dev = np.where(
                    valid_both, np.clip(raw_dev / base_scale, -10.0, 10.0), 0.0
                )
                nd = np.where(
                    valid_both, np.clip(raw_dev / dev_scale, -clip_val, clip_val), 0.0
                )

            norm_devs[w_i] = np.where(has_any, nd, 0.0)
            pers_start = max(0, w_i - k + 1)
            pers = np.mean(np.abs(norm_devs[pers_start : w_i + 1]) > 1.5, axis=0)

            feat_3d[w_i, has_any, 15] = rel_dev[has_any]
            feat_3d[w_i, has_any, 16] = nd[has_any]
            feat_3d[w_i, has_any, 17] = pers[has_any]

    flat = feat_3d.reshape(n_windows, n_sensors * n_per_sensor)
    return pd.DataFrame(flat, columns=feature_names)


def compute_window_sensor_deviation_score(
    feature_row: np.ndarray | pd.Series,
    norm_dev_indices: List[int],
    deviation_zscore_clip: float = 6.0,
) -> float:
    """
    Compute a normalized [0, 1] overall sensor deviation score for a single window
    from its causal `norm_dev` features across active sensors.
    """
    if not norm_dev_indices:
        return 0.0
    if isinstance(feature_row, pd.Series):
        vals = feature_row.iloc[norm_dev_indices].to_numpy(dtype=np.float64)
    else:
        vals = np.asarray(feature_row, dtype=np.float64)[norm_dev_indices]
    finite = np.abs(vals[np.isfinite(vals)])
    if len(finite) == 0:
        return 0.0
    top_k = np.sort(finite)[-min(3, len(finite)) :]
    raw_score = float(np.mean(top_k)) / max(float(deviation_zscore_clip) * 0.6, 1.0)
    return float(np.clip(raw_score, 0.0, 1.0))
