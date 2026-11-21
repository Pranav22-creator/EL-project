"""
Automatic dataset discovery, schema inspection, and loading for the 3W Dataset 2.0.0.

Adapts dynamically to whatever sensor columns, timestamp representation, and class
codes exist in data/raw/ without hard-coding sensor lists. Never modifies raw files.
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from ml.config_loader import ensure_project_dirs, load_config, resolve_path
from ml.dataset_acquisition import find_raw_data_files

logger = logging.getLogger("data_loader")

# Known non-sensor metadata / target columns in 3W Dataset 1.x / 2.x
NON_SENSOR_COLUMNS = {
    "timestamp",
    "time",
    "datetime",
    "date",
    "class",
    "state",
    "label",
    "target",
    "well_id",
    "recording_id",
    "index",
}

WELL_REGEX = re.compile(r"^(WELL-\d+)", re.IGNORECASE)


@dataclass
class RecordingInfo:
    recording_id: str
    well_id: str
    instance_source: str  # REAL, SIMULATED, HAND_DRAWN, OTHER
    folder_class: Optional[int]
    file_path: str
    relative_path: str
    file_size_bytes: int


def parse_recording_info(file_path: Path, raw_dir: Path) -> RecordingInfo:
    """Extract well identity, data source type, and folder class from file path."""
    stem = file_path.stem
    upper_stem = stem.upper()

    if upper_stem.startswith("WELL-"):
        instance_source = "REAL"
        match = WELL_REGEX.match(stem)
        well_id = match.group(1).upper() if match else stem.split("_")[0].upper()
    elif upper_stem.startswith("SIMULATED"):
        instance_source = "SIMULATED"
        well_id = f"SIMULATED_{stem}"
    elif upper_stem.startswith("DRAWN"):
        instance_source = "HAND_DRAWN"
        well_id = f"DRAWN_{stem}"
    else:
        instance_source = "OTHER"
        well_id = stem.split("_")[0]

    folder_class: Optional[int] = None
    parent_name = file_path.parent.name
    if parent_name.isdigit():
        folder_class = int(parent_name)

    rel_path = file_path.relative_to(raw_dir).as_posix()
    rec_id = f"{parent_name}__{stem}" if parent_name.isdigit() else stem

    return RecordingInfo(
        recording_id=rec_id,
        well_id=well_id,
        instance_source=instance_source,
        folder_class=folder_class,
        file_path=str(file_path),
        relative_path=rel_path,
        file_size_bytes=file_path.stat().st_size,
    )


def discover_recordings(
    config: Dict[str, Any],
    include_real_only: Optional[bool] = None,
) -> Tuple[List[RecordingInfo], Dict[str, int]]:
    """Discover all recording files under data/raw/ and categorize by source."""
    raw_dir = resolve_path(config["dataset"]["raw_dir"])
    if not raw_dir.exists():
        raise FileNotFoundError(
            f"Raw data directory not found at {raw_dir}. "
            "Run `python -m ml.dataset_acquisition` or place the 3W Dataset 2.0.0 under data/raw/."
        )

    all_files = find_raw_data_files(raw_dir)
    if not all_files:
        raise FileNotFoundError(
            f"No .parquet or .csv dataset files found under {raw_dir}. "
            "Run `python -m ml.dataset_acquisition` or extract 3W Dataset 2.0.0 into data/raw/."
        )

    source_counts: Dict[str, int] = {"REAL": 0, "SIMULATED": 0, "HAND_DRAWN": 0, "OTHER": 0}
    all_recs: List[RecordingInfo] = []
    for fp in all_files:
        info = parse_recording_info(fp, raw_dir)
        source_counts[info.instance_source] = source_counts.get(info.instance_source, 0) + 1
        all_recs.append(info)

    use_real_only = (
        config["dataset"].get("include_real_only", True)
        if include_real_only is None
        else include_real_only
    )
    if use_real_only:
        filtered = [r for r in all_recs if r.instance_source == "REAL"]
        if not filtered:
            logger.warning(
                "No WELL-* real files found; falling back to all %d discovered files.",
                len(all_recs),
            )
            filtered = all_recs
        return filtered, source_counts
    return all_recs, source_counts


def read_raw_recording(file_path: str | Path) -> Tuple[pd.DataFrame, str, str, List[str]]:
    """
    Read a single 3W parquet or csv recording without modifying the source file.

    Returns:
        df: DataFrame with explicit `timestamp` column, label column, and sensor columns
        timestamp_col: name of the timestamp column ("timestamp")
        label_col: detected event/class label column
        sensor_cols: list of detected numeric sensor columns
    """
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Recording file does not exist: {path}")

    suffix = path.suffix.lower()
    if suffix == ".parquet":
        df = pd.read_parquet(path)
    elif suffix == ".csv":
        df = pd.read_csv(path)
    else:
        raise ValueError(f"Unsupported recording format '{suffix}' for {path}")

    # Normalize timestamp column (in 3W 2.0.0 parquet, timestamp is commonly the DatetimeIndex)
    if "timestamp" not in [c.lower() for c in df.columns]:
        if isinstance(df.index, pd.DatetimeIndex) or (
            df.index.name and df.index.name.lower() in {"timestamp", "time", "datetime"}
        ):
            idx_name = df.index.name or "timestamp"
            df = df.reset_index()
            if idx_name != "timestamp":
                df = df.rename(columns={idx_name: "timestamp"})
        else:
            # Check if first column parses as datetime
            first_col = df.columns[0]
            if first_col.lower() in {"timestamp", "time", "datetime", "date"}:
                df = df.rename(columns={first_col: "timestamp"})
            else:
                df = df.reset_index().rename(columns={"index": "timestamp"})
    else:
        for c in list(df.columns):
            if c.lower() == "timestamp" and c != "timestamp":
                df = df.rename(columns={c: "timestamp"})

    # Identify label column dynamically
    label_col = None
    lower_map = {c.lower(): c for c in df.columns}
    for candidate in ("class", "label", "target", "event_class"):
        if candidate in lower_map:
            label_col = lower_map[candidate]
            break
    if label_col is None:
        raise ValueError(
            f"Could not detect class/event label column in {path.name}. Columns: {list(df.columns)}"
        )

    # Identify numeric sensor columns dynamically (never include target/state/timestamp)
    sensor_cols = [
        c
        for c in df.columns
        if c.lower() not in NON_SENSOR_COLUMNS
        and c != label_col
        and pd.api.types.is_numeric_dtype(df[c])
    ]
    return df, "timestamp", label_col, sensor_cols


def map_raw_label(raw_code: int, map_transient: bool = True) -> int:
    """
    Map raw 3W class code to target event class.

    In 3W Dataset 2.0.0:
      - 0: Normal Operation
      - 1..9: Steady-state abnormal event class k
      - 101..109: Transient (developing) phase of abnormal event class k (100 + k)
    """
    if map_transient and raw_code >= 100:
        return int(raw_code - 100)
    return int(raw_code)


def inspect_dataset(config: Dict[str, Any]) -> Dict[str, Any]:
    """
    Automatically inspect the full 3W Dataset 2.0.0 under data/raw/ before preprocessing.

    Saves a comprehensive inspection report to data/processed/dataset_inspection.json.
    """
    dirs = ensure_project_dirs(config)
    recordings, source_counts = discover_recordings(config)
    map_transient = config["dataset"].get("map_transient_to_event_class", True)
    class_names_cfg = {int(k): v for k, v in config["dataset"].get("class_names", {}).items()}

    total_observations = 0
    total_duplicate_timestamps = 0
    total_missing_labels = 0
    total_invalid_timestamps = 0
    sensor_non_null_counts: Dict[str, int] = {}
    sensor_total_counts: Dict[str, int] = {}
    raw_class_counts: Dict[int, int] = {}
    mapped_class_counts: Dict[int, int] = {}
    sampling_intervals: List[float] = []
    recording_durations: List[float] = []
    corrupted_files: List[Dict[str, str]] = []
    wells_summary: Dict[str, Dict[str, Any]] = {}
    recording_catalog: List[Dict[str, Any]] = []
    detected_label_col = "class"
    detected_timestamp_col = "timestamp"

    logger.info("Inspecting %d dataset recordings...", len(recordings))
    for rec in recordings:
        try:
            df, ts_col, label_col, sensor_cols = read_raw_recording(rec.file_path)
            detected_label_col = label_col
            detected_timestamp_col = ts_col
        except Exception as exc:
            logger.warning("Corrupted or unreadable file %s: %s", rec.file_path, exc)
            corrupted_files.append({"file_path": rec.relative_path, "error": str(exc)})
            continue

        n_rows = len(df)
        total_observations += n_rows

        # Timestamp inspection
        ts = pd.to_datetime(df[ts_col], errors="coerce")
        invalid_ts = int(ts.isna().sum())
        total_invalid_timestamps += invalid_ts
        valid_ts = ts.dropna()
        dup_ts = int(valid_ts.duplicated().sum())
        total_duplicate_timestamps += dup_ts

        duration_sec = 0.0
        median_dt = float("nan")
        if len(valid_ts) >= 2:
            ts_sorted = valid_ts.sort_values()
            duration_sec = float((ts_sorted.iloc[-1] - ts_sorted.iloc[0]).total_seconds())
            recording_durations.append(duration_sec)
            diffs = ts_sorted.diff().dt.total_seconds().dropna()
            pos_diffs = diffs[diffs > 0]
            if len(pos_diffs) > 0:
                median_dt = float(pos_diffs.median())
                sampling_intervals.append(median_dt)

        # Sensor availability & missingness
        for col in sensor_cols:
            non_null = int(df[col].notna().sum())
            sensor_non_null_counts[col] = sensor_non_null_counts.get(col, 0) + non_null
            sensor_total_counts[col] = sensor_total_counts.get(col, 0) + n_rows

        # Class distribution
        labels = pd.to_numeric(df[label_col], errors="coerce")
        miss_lbl = int(labels.isna().sum())
        total_missing_labels += miss_lbl
        valid_labels = labels.dropna().astype(int)

        rec_raw_classes: Dict[int, int] = {}
        rec_mapped_classes: Dict[int, int] = {}
        for code, cnt in valid_labels.value_counts().items():
            c_int = int(code)
            cnt_int = int(cnt)
            raw_class_counts[c_int] = raw_class_counts.get(c_int, 0) + cnt_int
            rec_raw_classes[c_int] = cnt_int

            mapped = map_raw_label(c_int, map_transient=map_transient)
            mapped_class_counts[mapped] = mapped_class_counts.get(mapped, 0) + cnt_int
            rec_mapped_classes[mapped] = rec_mapped_classes.get(mapped, 0) + cnt_int

        # Check presence of normal -> transient -> steady-state transitions
        has_normal = 0 in rec_raw_classes
        transient_codes = sorted([c for c in rec_raw_classes if c >= 100])
        steady_event_codes = sorted([c for c in rec_raw_classes if 1 <= c < 100])

        # Update per-well summary
        w = wells_summary.setdefault(
            rec.well_id,
            {
                "well_id": rec.well_id,
                "num_recordings": 0,
                "total_observations": 0,
                "event_classes": set(),
                "transient_classes": set(),
                "steady_event_classes": set(),
                "total_duration_seconds": 0.0,
            },
        )
        w["num_recordings"] += 1
        w["total_observations"] += n_rows
        w["event_classes"].update(rec_mapped_classes.keys())
        w["transient_classes"].update(transient_codes)
        w["steady_event_classes"].update(steady_event_codes)
        w["total_duration_seconds"] += duration_sec

        recording_catalog.append(
            {
                "recording_id": rec.recording_id,
                "well_id": rec.well_id,
                "instance_source": rec.instance_source,
                "folder_class": rec.folder_class,
                "relative_path": rec.relative_path,
                "file_path": rec.file_path,
                "num_observations": n_rows,
                "duration_seconds": round(duration_sec, 2),
                "median_sampling_seconds": round(median_dt, 4) if not np.isnan(median_dt) else None,
                "invalid_timestamps": invalid_ts,
                "duplicate_timestamps": dup_ts,
                "missing_labels": miss_lbl,
                "has_normal": has_normal,
                "transient_codes": transient_codes,
                "steady_event_codes": steady_event_codes,
                "mapped_classes": sorted(rec_mapped_classes.keys()),
                "raw_class_counts": {str(k): v for k, v in sorted(rec_raw_classes.items())},
                "sensor_columns": sensor_cols,
            }
        )

    # Finalize sensor stats
    all_sensors = sorted(sensor_total_counts.keys())
    sensor_missing_report: Dict[str, Dict[str, Any]] = {}
    for col in all_sensors:
        non_null = sensor_non_null_counts.get(col, 0)
        # Missing across ALL inspected observations (including files where column was absent)
        missing_count = max(0, total_observations - non_null)
        missing_ratio = missing_count / total_observations if total_observations > 0 else 1.0
        sensor_missing_report[col] = {
            "non_null_observations": non_null,
            "missing_observations": missing_count,
            "missing_ratio": round(missing_ratio, 6),
        }

    # Finalize per-well summary (convert sets to sorted lists)
    wells_list = []
    class_to_wells: Dict[int, set] = {}
    for wid, info in sorted(wells_summary.items()):
        ev_classes = sorted(info["event_classes"])
        for c in ev_classes:
            class_to_wells.setdefault(c, set()).add(wid)
        wells_list.append(
            {
                "well_id": wid,
                "num_recordings": info["num_recordings"],
                "total_observations": info["total_observations"],
                "event_classes": ev_classes,
                "transient_classes": sorted(info["transient_classes"]),
                "steady_event_classes": sorted(info["steady_event_classes"]),
                "total_duration_seconds": round(info["total_duration_seconds"], 2),
            }
        )

    # Read acquisition metadata if present
    acq_meta_path = resolve_path(config["dataset"]["raw_dir"]) / "acquisition_metadata.json"
    acq_meta = {}
    if acq_meta_path.exists():
        with acq_meta_path.open("r", encoding="utf-8") as f:
            acq_meta = json.load(f)

    inspection = {
        "dataset_name": config["dataset"]["name"],
        "dataset_version": config["dataset"]["version"],
        "source_uci_url": config["dataset"]["source_uci_url"],
        "source_github_url": config["dataset"]["source_github_url"],
        "figshare_doi": f"https://doi.org/{config['dataset']['figshare_doi']}",
        "acquisition_metadata": acq_meta,
        "include_real_only": config["dataset"].get("include_real_only", True),
        "raw_file_counts_by_source": source_counts,
        "inspected_recordings": len(recording_catalog),
        "corrupted_files_count": len(corrupted_files),
        "corrupted_files": corrupted_files,
        "num_unique_wells": len(wells_list),
        "total_observations": total_observations,
        "timestamp_column": detected_timestamp_col,
        "label_column": detected_label_col,
        "available_sensor_variables": all_sensors,
        "num_sensor_variables": len(all_sensors),
        "sensor_missing_analysis": sensor_missing_report,
        "total_invalid_timestamps": total_invalid_timestamps,
        "total_duplicate_timestamps": total_duplicate_timestamps,
        "total_missing_labels": total_missing_labels,
        "sampling_interval_seconds": {
            "median": round(float(np.median(sampling_intervals)), 4) if sampling_intervals else None,
            "min": round(float(np.min(sampling_intervals)), 4) if sampling_intervals else None,
            "max": round(float(np.max(sampling_intervals)), 4) if sampling_intervals else None,
        },
        "recording_duration_seconds": {
            "min": round(float(np.min(recording_durations)), 2) if recording_durations else None,
            "median": round(float(np.median(recording_durations)), 2) if recording_durations else None,
            "mean": round(float(np.mean(recording_durations)), 2) if recording_durations else None,
            "max": round(float(np.max(recording_durations)), 2) if recording_durations else None,
            "total_hours": round(float(np.sum(recording_durations)) / 3600.0, 2) if recording_durations else 0.0,
        },
        "raw_class_distribution": {str(k): v for k, v in sorted(raw_class_counts.items())},
        "mapped_class_distribution": {
            str(k): {
                "count": v,
                "name": class_names_cfg.get(k, f"Event Class {k}"),
                "num_wells": len(class_to_wells.get(k, set())),
                "wells": sorted(class_to_wells.get(k, set())),
            }
            for k, v in sorted(mapped_class_counts.items())
        },
        "wells_summary": wells_list,
        "recordings": recording_catalog,
    }

    out_path = dirs["processed_dir"] / "dataset_inspection.json"
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(inspection, f, indent=2)
    logger.info(
        "Dataset inspection complete: %d wells, %d recordings, %d observations, %d sensors. Saved to %s",
        inspection["num_unique_wells"],
        inspection["inspected_recordings"],
        inspection["total_observations"],
        inspection["num_sensor_variables"],
        out_path,
    )
    return inspection


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    cfg = load_config()
    inspect_dataset(cfg)

