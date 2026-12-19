"""
Step 1 & 2: Dataset Loading, Cleaning, and Sliding Time-Window Creation.

WHAT IT DOES:
  Loads real offshore oil-well recordings (WELL-*) from the official 3W Dataset 2.0.0,
  cleans timestamps/labels/sensor dropouts, slices continuous 1 Hz readings into
  60-second time windows, and determines true event onset timing where available.

WHY IT IS REQUIRED:
  Raw sensor files contain millions of 1-second rows, occasional missing labels,
  and varying durations. Cleaning and windowing turn raw sensor streams into
  structured time windows that XGBoost can learn from without seeing future data.

HOW IT WORKS:
  - Reads unmodified .parquet (or .csv) files from data/raw/.
  - Drops rows with missing timestamps or missing class labels (never fabricates labels).
  - Forward-fills brief sensor dropouts up to 60 seconds using ONLY past values.
  - Groups consecutive readings into sliding 60-second windows advancing every 10 seconds.

WHAT OUTPUT IT PRODUCES:
  - Cleaned recording DataFrames and window metadata (well_id, window_start, window_end,
    target_class, raw_label, and scientifically valid event_start_time if observable).
"""

from __future__ import annotations

import json
import logging
import re
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import requests
import yaml

logger = logging.getLogger("ml.dataset")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config.yaml"
WELL_REGEX = re.compile(r"^(WELL-\d+)", re.IGNORECASE)


def load_config(config_path: str | Path | None = None) -> Dict[str, Any]:
    """Load config.yaml from project root."""
    path = Path(config_path) if config_path else DEFAULT_CONFIG_PATH
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve_path(path_str: str | Path) -> Path:
    """Resolve relative paths against the project root directory."""
    p = Path(path_str)
    return p if p.is_absolute() else (PROJECT_ROOT / p)


def ensure_dirs(config: Dict[str, Any]) -> Dict[str, Path]:
    """Ensure required output folders exist without touching raw data."""
    dirs = {
        "raw_dir": resolve_path(config["dataset"]["raw_dir"]),
        "processed_dir": resolve_path(config["dataset"]["processed_dir"]),
        "model_dir": resolve_path(config["paths"]["xgboost_model_dir"]),
        "prep_dir": resolve_path(config["paths"]["preprocessing_dir"]),
        "meta_dir": resolve_path(config["paths"]["metadata_dir"]),
        "metrics_dir": resolve_path(config["paths"]["metrics_dir"]),
        "figures_dir": resolve_path(config["paths"]["figures_dir"]),
        "report_dir": resolve_path(config["paths"]["validation_report_dir"]),
    }
    for d in dirs.values():
        d.mkdir(parents=True, exist_ok=True)
    return dirs


def find_raw_files(raw_dir: Path) -> List[Path]:
    """Locate .parquet or .csv recording files inside data/raw/."""
    files = sorted(raw_dir.rglob("*.parquet"))
    if files:
        return files
    return [
        p for p in sorted(raw_dir.rglob("*.csv"))
        if p.name.lower() not in {"folds.csv", "dataset_summary.csv"}
    ]


def ensure_3w_dataset(config: Dict[str, Any]) -> Path:
    """Verify 3W Dataset 2.0.0 is present under data/raw/, or download it from Figshare."""
    raw_dir = resolve_path(config["dataset"]["raw_dir"])
    raw_dir.mkdir(parents=True, exist_ok=True)
    if find_raw_files(raw_dir):
        return raw_dir

    article_id = config["dataset"].get("figshare_article_id", "29205836")
    api_url = f"https://api.figshare.com/v2/articles/{article_id}"
    logger.info("Downloading 3W Dataset 2.0.0 from official Figshare API (%s)...", api_url)
    resp = requests.get(api_url, timeout=30)
    resp.raise_for_status()
    file_info = resp.json()["files"][0]
    zip_path = raw_dir / file_info.get("name", "3w_dataset_2.0.0.zip")

    with requests.get(file_info["download_url"], stream=True, timeout=60) as r:
        r.raise_for_status()
        with zip_path.open("wb") as f:
            for chunk in r.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    f.write(chunk)

    extract_dir = raw_dir / "3w_dataset_2.0.0"
    extract_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(extract_dir)

    meta = {
        "dataset_name": config["dataset"]["name"],
        "dataset_version": config["dataset"]["version"],
        "figshare_doi": f"https://doi.org/{config['dataset']['figshare_doi']}",
        "downloaded_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    with (raw_dir / "acquisition_metadata.json").open("w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    return raw_dir


def discover_real_recordings(config: Dict[str, Any]) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    """Find all unmodified real offshore well recordings (WELL-*) under data/raw/."""
    raw_dir = ensure_3w_dataset(config)
    all_files = find_raw_files(raw_dir)
    if not all_files:
        raise FileNotFoundError(
            f"No 3W dataset files found in {raw_dir}. Please download 3W Dataset 2.0.0 into data/raw/."
        )

    source_counts = {"REAL": 0, "SIMULATED": 0, "HAND_DRAWN": 0, "OTHER": 0}
    real_recs: List[Dict[str, Any]] = []

    for fp in all_files:
        stem = fp.stem
        upper = stem.upper()
        if upper.startswith("WELL-"):
            source = "REAL"
            m = WELL_REGEX.match(stem)
            well_id = m.group(1).upper() if m else stem.split("_")[0].upper()
        elif upper.startswith("SIMULATED"):
            source = "SIMULATED"
            well_id = stem
        elif upper.startswith("DRAWN"):
            source = "HAND_DRAWN"
            well_id = stem
        else:
            source = "OTHER"
            well_id = stem.split("_")[0]

        source_counts[source] += 1
        if config["dataset"].get("include_real_only", True) and source != "REAL":
            continue

        parent = fp.parent.name
        folder_class = int(parent) if parent.isdigit() else None
        rec_id = f"{parent}__{stem}" if parent.isdigit() else stem

        real_recs.append(
            {
                "recording_id": rec_id,
                "well_id": well_id,
                "folder_class": folder_class,
                "file_path": str(fp),
                "relative_path": fp.relative_to(raw_dir).as_posix(),
            }
        )

    return real_recs, source_counts


def read_and_clean_recording(
    file_path: str | Path,
    selected_sensors: List[str],
    ffill_limit: int = 60,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Load one unmodified 3W recording and clean it without any future leakage.
    Returns a clean DataFrame with columns: timestamp, raw_label, and selected_sensors.
    """
    path = Path(file_path)
    df = pd.read_parquet(path) if path.suffix.lower() == ".parquet" else pd.read_csv(path)

    # Ensure timestamp is an explicit column
    if "timestamp" not in [c.lower() for c in df.columns]:
        df = df.reset_index()
        df = df.rename(columns={df.columns[0]: "timestamp"})
    else:
        for c in list(df.columns):
            if c.lower() == "timestamp" and c != "timestamp":
                df = df.rename(columns={c: "timestamp"})

    # Detect class label column
    label_col = next((c for c in df.columns if c.lower() in {"class", "label", "target"}), None)
    if label_col is None:
        raise ValueError(f"Label column missing in {path.name}")

    raw_rows = len(df)
    ts = df["timestamp"] if pd.api.types.is_datetime64_any_dtype(df["timestamp"]) else pd.to_datetime(df["timestamp"], errors="coerce")
    lbl = df[label_col].to_numpy(dtype=np.float64, copy=False) if pd.api.types.is_numeric_dtype(df[label_col]) else pd.to_numeric(df[label_col], errors="coerce").to_numpy(dtype=np.float64)

    keep = ts.notna().to_numpy() & np.isfinite(lbl)
    if not np.any(keep):
        return pd.DataFrame(), {"raw_rows": raw_rows, "clean_rows": 0}

    data: Dict[str, Any] = {
        "timestamp": ts.iloc[keep].reset_index(drop=True),
        "raw_label": lbl[keep].astype(np.int32),
    }

    for sensor in selected_sensors:
        if sensor in df.columns:
            col = df[sensor]
            vals = col.to_numpy(dtype=np.float64, copy=True)[keep] if pd.api.types.is_numeric_dtype(col) else pd.to_numeric(col, errors="coerce").to_numpy(dtype=np.float64, copy=True)[keep]
            vals[~np.isfinite(vals)] = np.nan
            data[sensor] = vals
        else:
            data[sensor] = np.full(int(keep.sum()), np.nan, dtype=np.float64)

    clean = pd.DataFrame(data)
    if not clean["timestamp"].is_monotonic_increasing:
        clean = clean.sort_values("timestamp", kind="mergesort").reset_index(drop=True)

    # Remove duplicate timestamps keeping first causal reading
    if clean["timestamp"].duplicated().any():
        clean = clean.loc[~clean["timestamp"].duplicated(keep="first")].reset_index(drop=True)

    # Forward-fill short sensor dropouts using ONLY past readings
    if ffill_limit > 0 and len(clean) > 0:
        clean[selected_sensors] = clean[selected_sensors].ffill(limit=ffill_limit)

    stats = {
        "raw_rows": raw_rows,
        "clean_rows": len(clean),
        "dropped_missing_labels": int(raw_rows - keep.sum()),
    }
    return clean, stats


def analyze_event_timing(timestamps: pd.Series, raw_labels: np.ndarray) -> Dict[str, Any]:
    """
    Identify when a steady-state abnormal event begins (for valid Detection Lead Time).

    In 3W Dataset 2.0.0:
      - 0       = Normal Operation
      - 101-109 = Transient (early developing stage of event 1-9)
      - 1-9     = Steady-state (fully developed abnormal event)

    Lead time is marked valid ONLY if the recording has at least 60 seconds of
    pre-event baseline before a steady-state event (1-9) begins.
    """
    if len(raw_labels) == 0 or not np.any(raw_labels != 0):
        return {
            "has_abnormal_event": False,
            "dominant_event_class": 0,
            "transient_start_time": None,
            "event_start_time": None,
            "lead_time_eligible": False,
            "lead_time_reason": "Normal-only recording (no abnormal event occurred).",
        }

    abn = raw_labels[raw_labels != 0]
    mapped = np.where(abn >= 100, abn - 100, abn)
    vals, counts = np.unique(mapped, return_counts=True)
    dominant = int(vals[np.argmax(counts)])

    transient_idx = np.where(raw_labels >= 100)[0]
    steady_idx = np.where((raw_labels >= 1) & (raw_labels < 100))[0]
    transient_ts = pd.Timestamp(timestamps.iloc[int(transient_idx[0])]).isoformat() if len(transient_idx) > 0 else None

    if len(steady_idx) == 0:
        return {
            "has_abnormal_event": True,
            "dominant_event_class": dominant,
            "transient_start_time": transient_ts,
            "event_start_time": None,
            "lead_time_eligible": False,
            "lead_time_reason": "Recording only contains early transient labels (101-109) without a steady-state onset.",
        }

    first_steady = int(steady_idx[0])
    event_ts = pd.Timestamp(timestamps.iloc[first_steady]).isoformat()
    pre_sec = float((pd.Timestamp(timestamps.iloc[first_steady]) - pd.Timestamp(timestamps.iloc[0])).total_seconds())

    if pre_sec < 60.0:
        return {
            "has_abnormal_event": True,
            "dominant_event_class": dominant,
            "transient_start_time": transient_ts,
            "event_start_time": event_ts,
            "lead_time_eligible": False,
            "lead_time_reason": "Recording started already inside or less than 60s before the steady-state event.",
        }

    return {
        "has_abnormal_event": True,
        "dominant_event_class": dominant,
        "transient_start_time": transient_ts,
        "event_start_time": event_ts,
        "lead_time_eligible": True,
        "lead_time_reason": "Valid pre-event baseline and steady-state event onset observed.",
    }


def slice_time_windows(
    df_clean: pd.DataFrame,
    window_seconds: float = 60.0,
    step_seconds: float = 10.0,
    max_windows: Optional[int] = None,
    for_replay: bool = False,
) -> Tuple[List[Tuple[int, int]], np.ndarray]:
    """
    Create strictly causal sliding window index slices [start_idx, end_idx).
    Each window only looks at readings up to `window_end` (never future data).
    """
    timestamps = df_clean["timestamp"]
    t0 = pd.Timestamp(timestamps.iloc[0])
    t_sec = (timestamps - t0).dt.total_seconds().to_numpy(dtype=np.float64)
    total_dur = float(t_sec[-1]) if len(t_sec) > 0 else 0.0
    if total_dur < window_seconds * 0.5:
        return [], t_sec

    effective_step = float(step_seconds)
    # For multi-day recordings in interactive replay, adapt step stride to cover full timeline smoothly
    if for_replay and max_windows and max_windows > 0:
        est = (total_dur - window_seconds) / max(step_seconds, 1.0) + 1.0
        if est > max_windows:
            effective_step = float(np.ceil((total_dur - window_seconds) / max(1, max_windows - 1)))

    end_times = np.arange(window_seconds, total_dur + 1e-6, effective_step)
    if len(end_times) == 0:
        end_times = np.array([total_dur], dtype=np.float64)

    starts = np.searchsorted(t_sec, end_times - window_seconds, side="left")
    ends = np.searchsorted(t_sec, end_times, side="right")

    slices = [(int(s), int(e)) for s, e in zip(starts, ends) if (e - s) >= 10]
    if not slices:
        return [], t_sec

    # During training dataset build, keep contiguous segment centered around event start if very long
    if (not for_replay) and max_windows and len(slices) > max_windows:
        raw_labels = df_clean["raw_label"].to_numpy(dtype=np.int32)
        abn_rows = np.where(raw_labels != 0)[0]
        if len(abn_rows) == 0:
            slices = slices[:max_windows]
        else:
            first_abn = int(abn_rows[0])
            abn_win = next((i for i, (_, e) in enumerate(slices) if e - 1 >= first_abn), 0)
            pre = min(abn_win, max_windows // 3)
            s_i = max(0, abn_win - pre)
            e_i = min(len(slices), s_i + max_windows)
            s_i = max(0, e_i - max_windows)
            slices = slices[s_i:e_i]

    return slices, t_sec
