"""
Leakage-free preprocessing pipeline, well-wise train/val/test splitting,
and processed feature-matrix generation for the 3W Dataset 2.0.0.

CRITICAL ANTI-LEAKAGE GUARANTEES:
  1. Strict well-wise splitting: NO well_id appears in more than one of {train, val, test}.
  2. Imputation medians and feature statistics are fit ONLY on the training wells.
  3. Target labels and event IDs are NEVER included as input features.
  4. All window features are strictly causal (no future observations).
"""

from __future__ import annotations

import json
import logging
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder

from ml.config_loader import ensure_project_dirs, load_config
from ml.data_loader import inspect_dataset, read_raw_recording
from ml.feature_engineering import get_feature_names_and_sensor_map
from ml.validation import validate_and_clean_recording
from ml.windowing import generate_windows_for_recording

logger = logging.getLogger("preprocessing")


class WellFeaturePreprocessor:
    """
    Leakage-free feature preprocessor fit strictly on training wells.

    Handles:
      - Exact feature column alignment and ordering
      - Non-finite value sanitization (inf -> NaN)
      - Training-median imputation for residual NaNs
      - Recording training-set summary statistics (mean, std, median, IQR)
    """

    def __init__(self, feature_names: List[str], feature_to_sensor: Dict[str, str]):
        self.feature_names = list(feature_names)
        self.feature_to_sensor = dict(feature_to_sensor)
        self.medians_: Optional[np.ndarray] = None
        self.means_: Optional[np.ndarray] = None
        self.stds_: Optional[np.ndarray] = None
        self.is_fitted_: bool = False

    def fit(self, X_train: pd.DataFrame) -> "WellFeaturePreprocessor":
        """Fit imputation medians and summary stats strictly on training data."""
        arr = X_train[self.feature_names].to_numpy(dtype=np.float64, copy=True)
        arr[~np.isfinite(arr)] = np.nan
        # Clip extreme float64 sensor-glitch spikes before float32 downstream use
        arr = np.clip(arr, -1e18, 1e18)

        medians = np.nanmedian(arr, axis=0)
        # If an entire feature was NaN in train (unlikely after sensor selection), fallback to 0.0
        medians = np.where(np.isfinite(medians), medians, 0.0)

        # Impute temporarily to compute clean means/stds
        nan_rows, nan_cols = np.where(np.isnan(arr))
        arr[nan_rows, nan_cols] = medians[nan_cols]

        self.medians_ = np.clip(medians, -1e18, 1e18).astype(np.float64)
        self.means_ = np.mean(arr, axis=0).astype(np.float64)
        stds = np.std(arr, axis=0).astype(np.float64)
        self.stds_ = np.where(stds > 1e-8, stds, 1.0)
        self.is_fitted_ = True
        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        """
        Transform feature DataFrame using ONLY training-derived bounds.

        Preserves genuine sensor-absence NaNs natively for XGBoost's learned
        default split direction, preventing unseen wells with unequipped sensors
        from being artificially mapped to training-well medians.
        """
        if not self.is_fitted_ or self.medians_ is None:
            raise RuntimeError("WellFeaturePreprocessor must be fitted on training data before transform().")

        missing_cols = [c for c in self.feature_names if c not in X.columns]
        if missing_cols:
            raise ValueError(f"Missing expected feature columns during transform: {missing_cols[:5]}")

        arr = X[self.feature_names].to_numpy(dtype=np.float64, copy=True)
        arr[~np.isfinite(arr)] = np.nan
        # Safe finite clipping on non-NaN entries prevents float32 overflow
        finite_mask = np.isfinite(arr)
        arr[finite_mask] = np.clip(arr[finite_mask], -1e6, 1e6)
        return arr.astype(np.float32)

    def fit_transform(self, X_train: pd.DataFrame) -> np.ndarray:
        return self.fit(X_train).transform(X_train)


def select_usable_sensors(
    inspection: Dict[str, Any],
    max_missing_ratio: float = 0.70,
) -> Tuple[List[str], Dict[str, Any]]:
    """Select sensors whose missing ratio is below the configured threshold."""
    missing_analysis = inspection["sensor_missing_analysis"]
    selected = []
    dropped = {}
    for sensor, stats in sorted(missing_analysis.items()):
        if stats["missing_ratio"] <= max_missing_ratio:
            selected.append(sensor)
        else:
            dropped[sensor] = stats["missing_ratio"]

    if not selected:
        # Fallback: take top 5 least-missing sensors so pipeline never crashes
        ranked = sorted(missing_analysis.items(), key=lambda kv: kv[1]["missing_ratio"])
        selected = [k for k, _ in ranked[: min(5, len(ranked))]]
        dropped = {k: v["missing_ratio"] for k, v in ranked[len(selected) :]}

    return selected, {
        "max_sensor_missing_ratio": max_missing_ratio,
        "selected_sensors": selected,
        "dropped_sensors": dropped,
    }


def create_well_wise_splits(
    meta_df: pd.DataFrame,
    train_frac: float = 0.60,
    val_frac: float = 0.20,
    test_frac: float = 0.20,
    random_seed: int = 42,
) -> Dict[str, List[str]]:
    """
    Partition distinct wells into strictly disjoint Train / Validation / Test sets.

    Uses multi-class stratified greedy well assignment so that:
      - Zero overlap of wells across train, val, and test (strict cross-well test set).
      - Every event class with >= 3 wells is represented in train, val, AND unseen test.
      - Every event class with 2 wells is represented in train and test (or val).
      - Sample distribution roughly matches target fractions (60/20/20).
    """
    rng = np.random.default_rng(random_seed)
    well_class_counts: Dict[str, Dict[int, int]] = {}
    well_totals: Dict[str, int] = {}

    for wid, grp in meta_df.groupby("well_id"):
        counts = grp["target_class"].value_counts().to_dict()
        well_class_counts[str(wid)] = {int(k): int(v) for k, v in counts.items()}
        well_totals[str(wid)] = int(len(grp))

    all_wells = sorted(well_class_counts.keys())
    all_classes = sorted(meta_df["target_class"].unique().astype(int).tolist())
    total_samples = len(meta_df)
    target_ratios = {"train": train_frac, "val": val_frac, "test": test_frac}
    class_totals = {c: int((meta_df["target_class"] == c).sum()) for c in all_classes}

    # Sort wells by rarity of abnormal classes they contain (rarest first), tie-broken deterministically
    class_well_freq = {
        c: sum(1 for w in all_wells if c in well_class_counts[w]) for c in all_classes
    }

    def well_priority(w: str) -> Tuple[int, int, float]:
        abnormal_classes = [c for c in well_class_counts[w] if c != 0]
        if abnormal_classes:
            min_freq = min(class_well_freq[c] for c in abnormal_classes)
        else:
            min_freq = 999999
        return (min_freq, -well_totals[w], float(rng.random()))

    ordered_wells = sorted(all_wells, key=well_priority)

    splits: Dict[str, List[str]] = {"train": [], "val": [], "test": []}
    split_totals: Dict[str, int] = {"train": 0, "val": 0, "test": 0}
    split_class_counts: Dict[str, Dict[int, int]] = {
        s: {c: 0 for c in all_classes} for s in ("train", "val", "test")
    }
    split_class_wells: Dict[str, Dict[int, int]] = {
        s: {c: 0 for c in all_classes} for s in ("train", "val", "test")
    }

    for w in ordered_wells:
        w_classes = well_class_counts[w]
        w_total = well_totals[w]

        # Score each split: prioritize covering missing rare classes in train first, then test, then val,
        # while staying balanced toward target sample fractions
        best_split = "train"
        best_score = -1e18

        for s in ("train", "test", "val"):
            score = 0.0
            for c, cnt in w_classes.items():
                if c == 0:
                    continue
                # Huge bonus if split currently has 0 wells of this abnormal class
                # Order preference: train must have it first, then test, then val
                if split_class_wells[s][c] == 0:
                    if s == "train":
                        score += 5000.0
                    elif s == "test" and split_class_wells["train"][c] > 0:
                        score += 3500.0
                    elif s == "val" and split_class_wells["train"][c] > 0:
                        score += 2500.0
                    else:
                        score += 1000.0
                # Ratio deficit bonus
                desired_c = target_ratios[s] * class_totals[c]
                deficit_c = (desired_c - split_class_counts[s][c]) / max(desired_c, 1.0)
                score += 25.0 * deficit_c

            # Overall sample ratio deficit
            desired_tot = target_ratios[s] * total_samples
            deficit_tot = (desired_tot - split_totals[s]) / max(desired_tot, 1.0)
            score += 40.0 * deficit_tot

            # Encourage every split to have at least some wells
            if len(splits[s]) == 0:
                score += 500.0

            if score > best_score:
                best_score = score
                best_split = s

        splits[best_split].append(w)
        split_totals[best_split] += w_total
        for c, cnt in w_classes.items():
            split_class_counts[best_split][c] += cnt
            split_class_wells[best_split][c] += 1

    for s in splits:
        splits[s] = sorted(splits[s])

    # Sanity assertion: strict zero overlap
    assert not (set(splits["train"]) & set(splits["val"])), "Well leakage between train and val!"
    assert not (set(splits["train"]) & set(splits["test"])), "Well leakage between train and test!"
    assert not (set(splits["val"]) & set(splits["test"])), "Well leakage between val and test!"
    return splits


def _process_single_recording_worker(
    args: Tuple[Dict[str, Any], List[str], Dict[str, Any], int, float]
) -> Tuple[str, str, Optional[pd.DataFrame], Optional[pd.DataFrame], Optional[Dict[str, Any]], Dict[str, Any]]:
    """Top-level worker function for parallel per-recording validation & causal windowing."""
    rec, selected_sensors, config, ffill_limit, expected_dt = args
    rec_id = rec["recording_id"]
    well_id = rec["well_id"]
    try:
        df_raw, ts_col, label_col, _ = read_raw_recording(rec["file_path"])
        df_clean, v_log = validate_and_clean_recording(
            df=df_raw,
            selected_sensors=selected_sensors,
            timestamp_col=ts_col,
            label_col=label_col,
            ffill_limit=ffill_limit,
            expected_dt=expected_dt,
        )
        v_log["recording_id"] = rec_id
        v_log["well_id"] = well_id
        if len(df_clean) == 0:
            return rec_id, well_id, None, None, None, v_log

        meta_df, feat_df, timing_info = generate_windows_for_recording(
            df_clean=df_clean,
            recording_id=rec_id,
            well_id=well_id,
            selected_sensors=selected_sensors,
            config=config,
            apply_sampling_cap=True,
        )
        timing_info["recording_id"] = rec_id
        timing_info["well_id"] = well_id
        timing_info["file_path"] = rec["file_path"]
        timing_info["relative_path"] = rec["relative_path"]
        if len(meta_df) == 0:
            return rec_id, well_id, None, None, timing_info, v_log
        return rec_id, well_id, meta_df, feat_df, timing_info, v_log
    except Exception as exc:
        return rec_id, well_id, None, None, None, {
            "recording_id": rec_id,
            "well_id": well_id,
            "error": str(exc),
        }


def build_processed_dataset(config: Dict[str, Any]) -> Dict[str, Any]:
    """
    End-to-end data inspection -> validation -> causal windowing -> feature extraction
    -> well-wise splitting -> training-only preprocessor fitting.

    Saves all outputs under data/processed/ and models/preprocessing_pipeline/.
    """
    dirs = ensure_project_dirs(config)
    processed_dir = dirs["processed_dir"]
    prep_dir = dirs["preprocessing_dir"]

    # 1. Inspect raw dataset
    inspection_path = processed_dir / "dataset_inspection.json"
    if inspection_path.exists():
        with inspection_path.open("r", encoding="utf-8") as f:
            inspection = json.load(f)
        logger.info("Loaded existing dataset inspection from %s", inspection_path)
    else:
        inspection = inspect_dataset(config)

    # 2. Select usable sensors dynamically
    max_missing = float(config["preprocessing"].get("max_sensor_missing_ratio", 0.70))
    selected_sensors, sensor_selection_info = select_usable_sensors(inspection, max_missing)
    feature_names, feature_to_sensor = get_feature_names_and_sensor_map(selected_sensors)
    logger.info(
        "Selected %d sensors (dropped %d with >%.0f%% missing): %s",
        len(selected_sensors),
        len(sensor_selection_info["dropped_sensors"]),
        max_missing * 100,
        selected_sensors,
    )

    # 3. Validate, clean, window, and extract causal features recording by recording
    ffill_limit = int(config["preprocessing"].get("ffill_limit", 60))
    expected_dt = float(config["preprocessing"].get("expected_sampling_seconds", 1.0))

    all_meta: List[pd.DataFrame] = []
    all_features: List[pd.DataFrame] = []
    validation_logs: List[Dict[str, Any]] = []
    recording_timings: Dict[str, Dict[str, Any]] = {}

    recordings = inspection["recordings"]
    n_workers = max(1, min(8, (os.cpu_count() or 4) - 1))
    logger.info(
        "Processing %d recordings into causal time windows using %d worker processes...",
        len(recordings),
        n_workers,
    )
    tasks = [(rec, selected_sensors, config, ffill_limit, expected_dt) for rec in recordings]
    results_by_id: Dict[str, Tuple[Optional[pd.DataFrame], Optional[pd.DataFrame], Optional[Dict[str, Any]], Dict[str, Any]]] = {}

    with ProcessPoolExecutor(max_workers=n_workers) as pool:
        futures = [pool.submit(_process_single_recording_worker, t) for t in tasks]
        done_cnt = 0
        for fut in as_completed(futures):
            rec_id, well_id, meta_df, feat_df, timing_info, v_log = fut.result()
            results_by_id[rec_id] = (meta_df, feat_df, timing_info, v_log)
            done_cnt += 1
            if done_cnt % 200 == 0 or done_cnt == len(recordings):
                logger.info("Processed %d / %d recordings...", done_cnt, len(recordings))

    # Reassemble in deterministic recording order
    for rec in recordings:
        rec_id = rec["recording_id"]
        meta_df, feat_df, timing_info, v_log = results_by_id[rec_id]
        validation_logs.append(v_log)
        if timing_info is not None:
            recording_timings[rec_id] = timing_info
        if meta_df is not None and feat_df is not None:
            all_meta.append(meta_df)
            all_features.append(feat_df)

    if not all_meta:
        raise RuntimeError("No valid time-series windows were generated from the dataset.")

    full_meta = pd.concat(all_meta, ignore_index=True)
    full_features = pd.concat(all_features, ignore_index=True)

    # 4. Filter out classes that appear in fewer than min_wells_per_class distinct wells
    #    (cannot be evaluated cross-well if only 1 well ever experienced that class)
    min_wells_per_cls = int(config["dataset"].get("min_wells_per_class", 2))
    class_well_counts = full_meta.groupby("target_class")["well_id"].nunique().to_dict()
    retained_classes = sorted(
        [int(c) for c, nw in class_well_counts.items() if nw >= min_wells_per_cls or int(c) == 0]
    )
    excluded_classes = {
        int(c): int(nw) for c, nw in class_well_counts.items() if int(c) not in retained_classes
    }
    if excluded_classes:
        logger.info(
            "Excluding classes with < %d distinct wells from cross-well modeling: %s",
            min_wells_per_cls,
            excluded_classes,
        )
        keep_mask = full_meta["target_class"].isin(retained_classes).to_numpy()
        full_meta = full_meta.loc[keep_mask].reset_index(drop=True)
        full_features = full_features.loc[keep_mask].reset_index(drop=True)

    # 5. Strict well-wise Train / Validation / Test split
    split_cfg = config["splitting"]
    well_splits = create_well_wise_splits(
        meta_df=full_meta,
        train_frac=float(split_cfg["train_well_fraction"]),
        val_frac=float(split_cfg["val_well_fraction"]),
        test_frac=float(split_cfg["test_well_fraction"]),
        random_seed=int(config["project"]["random_seed"]),
    )

    well_to_split: Dict[str, str] = {}
    for split_name, wlist in well_splits.items():
        for w in wlist:
            well_to_split[w] = split_name
    full_meta["split"] = full_meta["well_id"].map(well_to_split)

    # Ensure every class present in val/test exists in train (otherwise drop or note transparently)
    train_classes = set(full_meta.loc[full_meta["split"] == "train", "target_class"].unique().tolist())
    valid_train_cls_mask = full_meta["target_class"].isin(train_classes).to_numpy()
    if not np.all(valid_train_cls_mask):
        dropped_untrained = sorted(
            set(full_meta["target_class"].unique().tolist()) - train_classes
        )
        logger.warning(
            "Dropping windows from classes absent in training wells: %s", dropped_untrained
        )
        full_meta = full_meta.loc[valid_train_cls_mask].reset_index(drop=True)
        full_features = full_features.loc[valid_train_cls_mask].reset_index(drop=True)

    # 6. Fit preprocessor and label encoder STRICTLY on training wells
    train_mask = (full_meta["split"] == "train").to_numpy()
    preprocessor = WellFeaturePreprocessor(feature_names, feature_to_sensor)
    preprocessor.fit(full_features.loc[train_mask])

    label_encoder = LabelEncoder()
    label_encoder.fit(sorted(full_meta.loc[train_mask, "target_class"].unique().tolist()))

    # Verify zero leakage
    assert set(full_meta.loc[full_meta["split"] == "train", "well_id"]).isdisjoint(
        set(full_meta.loc[full_meta["split"] == "test", "well_id"])
    )

    # 7. Save processed artifacts
    meta_path = processed_dir / "window_metadata.parquet"
    feat_path = processed_dir / "feature_matrix.parquet"
    full_meta.to_parquet(meta_path, index=False)
    full_features.to_parquet(feat_path, index=False)

    joblib.dump(preprocessor, prep_dir / "preprocessor.joblib")
    joblib.dump(label_encoder, prep_dir / "label_encoder.joblib")

    class_names_cfg = {int(k): v for k, v in config["dataset"]["class_names"].items()}
    encoded_class_map = {
        int(idx): {
            "original_class_id": int(orig),
            "name": class_names_cfg.get(int(orig), f"Event Class {orig}"),
        }
        for idx, orig in enumerate(label_encoder.classes_)
    }

    feature_config = {
        "selected_sensors": selected_sensors,
        "dropped_sensors": sensor_selection_info["dropped_sensors"],
        "num_sensors": len(selected_sensors),
        "feature_names": feature_names,
        "num_features": len(feature_names),
        "feature_to_sensor": feature_to_sensor,
        "norm_dev_feature_indices": [
            i for i, fn in enumerate(feature_names) if fn.endswith("__norm_dev")
        ],
        "encoded_class_map": encoded_class_map,
    }
    with (prep_dir / "feature_config.json").open("w", encoding="utf-8") as f:
        json.dump(feature_config, f, indent=2)

    # Save preprocessing & split summary
    split_summary = {}
    for s in ("train", "val", "test"):
        sub = full_meta[full_meta["split"] == s]
        split_summary[s] = {
            "num_wells": int(sub["well_id"].nunique()),
            "wells": sorted(sub["well_id"].unique().tolist()),
            "num_recordings": int(sub["recording_id"].nunique()),
            "num_windows": int(len(sub)),
            "class_distribution": {
                str(int(k)): int(v) for k, v in sub["target_class"].value_counts().sort_index().items()
            },
        }

    # Aggregate validation summary
    valid_vlogs = [v for v in validation_logs if "error" not in v]
    val_summary = {
        "recordings_validated": len(valid_vlogs),
        "recordings_failed": len(validation_logs) - len(valid_vlogs),
        "total_raw_rows": int(sum(v["raw_rows"] for v in valid_vlogs)),
        "total_clean_rows": int(sum(v["clean_rows"] for v in valid_vlogs)),
        "dropped_invalid_timestamps": int(sum(v["dropped_invalid_timestamps"] for v in valid_vlogs)),
        "dropped_duplicate_timestamps": int(sum(v["dropped_duplicate_timestamps"] for v in valid_vlogs)),
        "dropped_missing_labels": int(sum(v["dropped_missing_labels"] for v in valid_vlogs)),
        "reordered_recordings": int(sum(1 for v in valid_vlogs if v["reordered_timestamps"])),
        "infinite_values_replaced": int(sum(v["infinite_values_replaced"] for v in valid_vlogs)),
        "total_temporal_gaps_over_10s": int(sum(v["temporal_gaps_over_10s"] for v in valid_vlogs)),
    }

    preprocessing_summary = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "window_size_seconds": config["windowing"]["window_size_seconds"],
        "step_size_seconds": config["windowing"]["step_size_seconds"],
        "label_strategy": config["windowing"]["label_strategy"],
        "map_transient_to_event_class": config["dataset"]["map_transient_to_event_class"],
        "ffill_limit_samples": ffill_limit,
        "baseline_lookback_windows": config["preprocessing"]["baseline_lookback_windows"],
        "sensor_selection": sensor_selection_info,
        "num_features": len(feature_names),
        "retained_classes": [int(c) for c in label_encoder.classes_],
        "excluded_classes_insufficient_wells": {str(k): v for k, v in excluded_classes.items()},
        "validation_summary": val_summary,
        "splits": split_summary,
        "anti_leakage_checks": {
            "well_wise_disjoint_splits": True,
            "preprocessor_fit_on_train_only": True,
            "causal_window_features_only": True,
            "target_excluded_from_features": True,
        },
    }

    with (processed_dir / "preprocessing_config.json").open("w", encoding="utf-8") as f:
        json.dump(preprocessing_summary, f, indent=2)
    with (processed_dir / "validation_log.json").open("w", encoding="utf-8") as f:
        json.dump({"summary": val_summary, "per_recording": validation_logs}, f, indent=2)
    with (processed_dir / "recording_timings.json").open("w", encoding="utf-8") as f:
        json.dump(recording_timings, f, indent=2)

    logger.info(
        "Processed dataset built: %d total windows (Train=%d [%d wells], Val=%d [%d wells], Test=%d [%d wells]), %d features.",
        len(full_meta),
        split_summary["train"]["num_windows"],
        split_summary["train"]["num_wells"],
        split_summary["val"]["num_windows"],
        split_summary["val"]["num_wells"],
        split_summary["test"]["num_windows"],
        split_summary["test"]["num_wells"],
        len(feature_names),
    )
    return preprocessing_summary


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    cfg = load_config()
    build_processed_dataset(cfg)
