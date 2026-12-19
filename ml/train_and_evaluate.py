"""
Step 6: Simple End-to-End XGBoost Training, Unseen-Well Testing, Cross-Well Validation,
Early-Warning Evaluation, and Reporting.

WHAT IT DOES:
  1. Loads all real 3W oil-well recordings and extracts 6 simple features per sensor.
  2. Splits oil wells strictly into Training Wells (75%) and Completely Unseen Test Wells (25%).
  3. Trains ONE single XGBoost Classifier on the Training Wells.
  4. Evaluates real predictions on Unseen Test Wells, runs 5-fold Cross-Well Validation,
     computes Early-Warning & Detection Lead Time results, and computes Global SHAP importance.
  5. Saves the trained model, evaluation JSON, PNG figures, and a clear validation report.

WHY IT IS REQUIRED:
  Evaluating on completely unseen wells proves whether the model generalizes to new
  offshore wells rather than just memorizing training wells.

HOW IT WORKS:
  - Uses balanced class weights (capped at 40x) so rare abnormal events are not ignored.
  - Evaluates both classification metrics (Accuracy, Precision, Recall, F1, Confusion Matrix)
    and early-warning metrics (early detections, missed events, false warnings, lead time).

WHAT OUTPUT IT PRODUCES:
  - Saved model: models/xgboost_model/final_model.json
  - Saved evaluation summary: reports/metrics/evaluation_summary.json
  - Saved figures & markdown report under reports/
"""

from __future__ import annotations

import json
import logging
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import lightgbm as lgb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.class_weight import compute_sample_weight

from ml.dataset import (
    analyze_event_timing,
    discover_real_recordings,
    ensure_dirs,
    load_config,
    read_and_clean_recording,
    resolve_path,
    slice_time_windows,
)
from ml.explain import SimpleShapExplainer
from ml.features import extract_simple_features, get_feature_names_and_map
from ml.hierarchical_model import HierarchicalOilWellModel, predict_from_probs
from ml.warning_and_risk import evaluate_early_warning_and_risk

logger = logging.getLogger("ml.train_and_evaluate")


def _process_one_recording(
    args: Tuple[Dict[str, Any], List[str], Dict[str, Any]]
) -> Tuple[str, Optional[pd.DataFrame], Optional[np.ndarray], Optional[np.ndarray], Optional[Dict[str, Any]], Dict[str, Any]]:
    """Worker function: clean one recording, slice 60s windows, extract 6 features/sensor."""
    rec, selected_sensors, config = args
    rec_id = rec["recording_id"]
    well_id = rec["well_id"]
    w_cfg = config["windowing"]
    map_trans = bool(config["dataset"].get("map_transient_to_event_class", True))

    try:
        df_clean, stats = read_and_clean_recording(
            rec["file_path"],
            selected_sensors=selected_sensors,
            ffill_limit=int(w_cfg.get("ffill_limit", 60)),
        )
        if len(df_clean) == 0:
            return rec_id, None, None, None, None, stats

        raw_labels = df_clean["raw_label"].to_numpy(dtype=np.int32)
        timing = analyze_event_timing(df_clean["timestamp"], raw_labels)
        timing["recording_id"] = rec_id
        timing["well_id"] = well_id
        timing["file_path"] = rec["file_path"]
        timing["relative_path"] = rec["relative_path"]
        timing["num_observations"] = int(stats["raw_rows"])
        timing["duration_seconds"] = round(
            float((df_clean["timestamp"].iloc[-1] - df_clean["timestamp"].iloc[0]).total_seconds()), 1
        ) if len(df_clean) >= 2 else 0.0

        max_win = (
            int(w_cfg.get("max_windows_per_event_recording", 300))
            if timing["has_abnormal_event"]
            else int(w_cfg.get("max_windows_per_normal_recording", 150))
        )
        slices, t_sec = slice_time_windows(
            df_clean,
            window_seconds=float(w_cfg["window_size_seconds"]),
            step_seconds=float(w_cfg["step_size_seconds"]),
            max_windows=max_win,
            for_replay=False,
        )
        if not slices:
            return rec_id, None, None, None, timing, stats

        sensor_mat = df_clean[selected_sensors].to_numpy(dtype=np.float64, copy=False)
        X_rec, dev_scores = extract_simple_features(sensor_mat, selected_sensors, slices)

        rows = []
        ts_series = df_clean["timestamp"]
        for w_i, (s_idx, e_idx) in enumerate(slices):
            end_row = e_idx - 1
            raw_lbl = int(raw_labels[end_row])
            target_cls = (raw_lbl - 100) if (map_trans and raw_lbl >= 100) else raw_lbl
            rows.append(
                {
                    "recording_id": rec_id,
                    "well_id": well_id,
                    "window_idx": w_i,
                    "window_start": pd.Timestamp(ts_series.iloc[s_idx]).isoformat(),
                    "window_end": pd.Timestamp(ts_series.iloc[end_row]).isoformat(),
                    "elapsed_seconds": round(float(t_sec[end_row]), 1),
                    "raw_label": raw_lbl,
                    "target_class": int(target_cls),
                    "is_transient": bool(raw_lbl >= 100),
                    "is_steady_event": bool(1 <= raw_lbl < 100),
                }
            )
        return rec_id, pd.DataFrame(rows), X_rec, dev_scores, timing, stats
    except Exception as exc:
        return rec_id, None, None, None, None, {"error": str(exc), "raw_rows": 0, "clean_rows": 0}


def split_wells_train_test(
    meta_df: pd.DataFrame,
    train_fraction: float = 0.75,
    seed: int = 42,
) -> Tuple[List[str], List[str]]:
    """
    Split distinct oil wells strictly into Training Wells and Unseen Test Wells.
    Guarantees zero well overlap while distributing rare abnormal event classes across both splits.
    """
    rng = np.random.default_rng(seed)
    well_classes: Dict[str, Dict[int, int]] = {}
    well_sizes: Dict[str, int] = {}
    for wid, grp in meta_df.groupby("well_id"):
        well_classes[str(wid)] = {int(k): int(v) for k, v in grp["target_class"].value_counts().items()}
        well_sizes[str(wid)] = int(len(grp))

    all_wells = sorted(well_classes.keys())
    all_classes = sorted(meta_df["target_class"].unique().astype(int).tolist())
    class_well_freq = {c: sum(1 for w in all_wells if c in well_classes[w]) for c in all_classes}

    def priority(w: str):
        abn = [c for c in well_classes[w] if c != 0]
        return (min((class_well_freq[c] for c in abn), default=9999), -well_sizes[w], float(rng.random()))

    ordered = sorted(all_wells, key=priority)
    train_wells, test_wells = [], []
    train_n, test_n = 0, 0
    total_n = len(meta_df)
    train_cls_wells = {c: 0 for c in all_classes}
    test_cls_wells = {c: 0 for c in all_classes}

    for w in ordered:
        abn_c = [c for c in well_classes[w] if c != 0]
        score_tr = 0.0
        score_te = 0.0
        for c in abn_c:
            # Make sure training gets every class first, then test gets unseen wells of that class
            if train_cls_wells[c] == 0:
                score_tr += 5000.0
            elif test_cls_wells[c] == 0:
                score_te += 4000.0
        # Balance total window ratio toward 75 / 25
        score_tr += 100.0 * ((train_fraction * total_n - train_n) / max(1.0, total_n))
        score_te += 100.0 * (((1.0 - train_fraction) * total_n - test_n) / max(1.0, total_n))

        if score_tr >= score_te:
            train_wells.append(w)
            train_n += well_sizes[w]
            for c in well_classes[w]:
                train_cls_wells[c] += 1
        else:
            test_wells.append(w)
            test_n += well_sizes[w]
            for c in well_classes[w]:
                test_cls_wells[c] += 1

    assert set(train_wells).isdisjoint(set(test_wells)), "Well overlap detected!"
    return sorted(train_wells), sorted(test_wells)


def _class_weights(y: np.ndarray) -> np.ndarray:
    """Balanced class weights capped cleanly at 40x to handle imbalanced abnormal events."""
    w = compute_sample_weight(class_weight="balanced", y=y)
    w = np.power(w, 0.85)
    min_w = float(np.min(w))
    if min_w > 0:
        w = np.minimum(w, min_w * 40.0)
    return (w / np.mean(w)).astype(np.float32)


def build_xgb_model(config: Dict[str, Any], num_classes: int, seed_offset: int = 0) -> xgb.XGBClassifier:
    """Create the single primary XGBoost classifier with straightforward config parameters."""
    x = config["xgboost"]
    return xgb.XGBClassifier(
        objective="multi:softprob",
        num_class=num_classes,
        eval_metric="mlogloss",
        tree_method="hist",
        n_jobs=-1,
        random_state=int(config["project"]["random_seed"]) + seed_offset,
        n_estimators=int(x["n_estimators"]),
        max_depth=int(x["max_depth"]),
        learning_rate=float(x["learning_rate"]),
        subsample=float(x["subsample"]),
        colsample_bytree=float(x["colsample_bytree"]),
        min_child_weight=float(x["min_child_weight"]),
        reg_alpha=float(x["reg_alpha"]),
        reg_lambda=float(x["reg_lambda"]),
    )


def _load_aux_sim_drawn_abnormal_windows(
    config: Dict[str, Any],
    selected_sensors: List[str],
    le: LabelEncoder,
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    """
    Load 3W v2.0.0 SIMULATED_* and DRAWN_* abnormal windows STRICTLY for Stage-2 training.
    These files are NEVER placed into recording_catalog.json, window_metadata.parquet,
    unseen test holdout evaluation, or cross-well test folds.
    """
    ds_cfg = config["dataset"]
    if not ds_cfg.get("include_aux_sim_drawn_for_training", False):
        return None, None

    raw_root = resolve_path(ds_cfg["raw_dir"]) / "3w_dataset_2.0.0"
    if not raw_root.exists():
        raw_root = resolve_path(ds_cfg["raw_dir"])

    max_sim = int(ds_cfg.get("aux_sim_drawn_max_per_class", 30))
    max_win = int(ds_cfg.get("aux_sim_drawn_max_windows", 100))
    w_cfg = config["windowing"]
    valid_orig = {int(c) for c in le.classes_ if int(c) != 0}
    orig_to_enc = {int(c): int(i) for i, c in enumerate(le.classes_)}

    aux_files: List[Path] = []
    for cls_id in sorted(valid_orig):
        cdir = raw_root / str(cls_id)
        if not cdir.exists():
            continue
        aux_files.extend(sorted(cdir.glob("SIMULATED_*.parquet"))[:max_sim])
        aux_files.extend(sorted(cdir.glob("DRAWN_*.parquet")))

    if not aux_files:
        return None, None

    def _proc_one(fp: Path) -> Optional[Tuple[np.ndarray, np.ndarray]]:
        try:
            df, _ = read_and_clean_recording(
                fp,
                selected_sensors=selected_sensors,
                ffill_limit=int(w_cfg.get("ffill_limit", 60)),
            )
            if len(df) == 0:
                return None
            slices, _ = slice_time_windows(
                df,
                window_seconds=float(w_cfg["window_size_seconds"]),
                step_seconds=float(w_cfg["step_size_seconds"]),
                max_windows=max_win,
                for_replay=True,
            )
            if not slices:
                return None
            mat = df[selected_sensors].to_numpy(dtype=np.float64, copy=False)
            X_r, _ = extract_simple_features(mat, selected_sensors, slices)
            raw_lbls = df["raw_label"].to_numpy(dtype=np.int32)
            y_orig = np.array(
                [(int(raw_lbls[e - 1]) - 100) if int(raw_lbls[e - 1]) >= 100 else int(raw_lbls[e - 1]) for _, e in slices],
                dtype=np.int32,
            )
            keep = np.isin(y_orig, list(valid_orig))
            if not np.any(keep):
                return None
            y_enc = np.array([orig_to_enc[int(c)] for c in y_orig[keep]], dtype=np.int32)
            return X_r[keep], y_enc
        except Exception:
            return None

    X_parts, y_parts = [], []
    n_workers = max(1, min(4, os.cpu_count() or 4))
    with ThreadPoolExecutor(max_workers=n_workers) as pool:
        for res in pool.map(_proc_one, aux_files):
            if res is not None:
                X_parts.append(res[0])
                y_parts.append(res[1])

    if not X_parts:
        return None, None

    X_aux = np.vstack(X_parts).astype(np.float32)
    y_aux = np.concatenate(y_parts).astype(np.int32)
    logger.info(
        "Loaded %d auxiliary SIMULATED+DRAWN abnormal windows from %d files (Stage-2 training only).",
        len(X_aux),
        len(aux_files),
    )
    return X_aux, y_aux


def compute_metrics(
    y_true: np.ndarray,
    probs: np.ndarray,
    le: LabelEncoder,
    class_names: Dict[int, str],
    normal_col: int,
    warning_threshold: float = 0.45,
) -> Dict[str, Any]:
    """Compute genuine classification metrics and confusion matrix from real predictions."""
    y_pred = predict_from_probs(probs, normal_col=normal_col, warning_threshold=warning_threshold)
    all_labels = list(range(len(le.classes_)))
    present = sorted(np.unique(y_true).tolist())

    cm = confusion_matrix(y_true, y_pred, labels=all_labels)
    abn_true = (y_true != normal_col).astype(int)
    abn_pred = (y_pred != normal_col).astype(int)
    tn = int(np.sum((abn_true == 0) & (abn_pred == 0)))
    fp = int(np.sum((abn_true == 0) & (abn_pred == 1)))
    fn = int(np.sum((abn_true == 1) & (abn_pred == 0)))
    tp = int(np.sum((abn_true == 1) & (abn_pred == 1)))

    p_abn = 1.0 - np.asarray(probs[:, normal_col], dtype=np.float64)
    if len(np.unique(abn_true)) == 2:
        bin_roc = round(float(roc_auc_score(abn_true, p_abn)), 4)
        bin_pr = round(float(average_precision_score(abn_true, p_abn)), 4)
    else:
        bin_roc = None
        bin_pr = None

    per_class = []
    for idx in all_labels:
        orig_id = int(le.classes_[idx])
        y_b = (y_true == idx).astype(int)
        p_b = (y_pred == idx).astype(int)
        per_class.append(
            {
                "class_id": orig_id,
                "class_name": class_names.get(orig_id, f"Event {orig_id}"),
                "support": int(y_b.sum()),
                "precision": round(float(precision_score(y_b, p_b, zero_division=0)), 4),
                "recall": round(float(recall_score(y_b, p_b, zero_division=0)), 4),
                "f1_score": round(float(f1_score(y_b, p_b, zero_division=0)), 4),
            }
        )

    return {
        "num_samples": int(len(y_true)),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, labels=present, average="macro", zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, labels=present, average="macro", zero_division=0)), 4),
        "macro_f1": round(float(f1_score(y_true, y_pred, labels=present, average="macro", zero_division=0)), 4),
        "weighted_f1": round(float(f1_score(y_true, y_pred, labels=present, average="weighted", zero_division=0)), 4),
        "binary_roc_auc": bin_roc,
        "binary_pr_auc": bin_pr,
        "false_alarm_rate": round(fp / max(1, fp + tn), 4),
        "missed_event_rate": round(fn / max(1, fn + tp), 4),
        "abnormal_detection_recall": round(tp / max(1, tp + fn), 4),
        "confusion_matrix": cm.tolist(),
        "class_labels": [
            {"class_id": int(le.classes_[i]), "class_name": class_names.get(int(le.classes_[i]), f"Event {le.classes_[i]}")}
            for i in all_labels
        ],
        "per_class": per_class,
    }


def _save_simple_figures(
    test_metrics: Dict[str, Any],
    global_shap: Dict[str, Any],
    cross_well: Dict[str, Any],
    figures_dir: Path,
) -> List[str]:
    """Generate 3 clean, presentation-ready PNG charts."""
    # Clear old figure files first so folder stays tidy
    for old_png in figures_dir.glob("*.png"):
        old_png.unlink(missing_ok=True)

    plt.rcParams.update({"figure.dpi": 130, "axes.grid": True, "grid.alpha": 0.25})
    saved: List[str] = []

    # 1. Confusion Matrix
    cm = np.asarray(test_metrics["confusion_matrix"], dtype=np.int64)
    lbls = [c["class_name"][:22] for c in test_metrics["class_labels"]]
    row_sum = cm.sum(axis=1, keepdims=True)
    cm_norm = np.divide(cm, row_sum, out=np.zeros_like(cm, dtype=float), where=row_sum > 0)
    fig, ax = plt.subplots(figsize=(8.5, 6.5))
    im = ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=1)
    plt.colorbar(im, ax=ax, label="Recall per Class")
    ax.set_xticks(range(len(lbls)))
    ax.set_yticks(range(len(lbls)))
    ax.set_xticklabels(lbls, rotation=38, ha="right", fontsize=8)
    ax.set_yticklabels(lbls, fontsize=8)
    ax.set_xlabel("Predicted Event")
    ax.set_ylabel("Actual Event")
    ax.set_title("Two-Stage Hierarchical LightGBM + XGBoost Confusion Matrix (Unseen Wells)")
    for r in range(cm.shape[0]):
        for c in range(cm.shape[1]):
            ax.text(c, r, str(cm[r, c]), ha="center", va="center", color="white" if cm_norm[r, c] > 0.5 else "black", fontsize=8)
    ax.grid(False)
    fig.tight_layout()
    fig.savefig(figures_dir / "confusion_matrix.png")
    plt.close(fig)
    saved.append("confusion_matrix.png")

    # 2. Global SHAP Sensor Importance
    top_s = global_shap["top_sensors"][:8][::-1]
    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.barh([s["label"] for s in top_s], [s["share_pct"] for s in top_s], color="#0284c7")
    ax.set_xlabel("Share of Model Decision Influence (%)")
    ax.set_title("Most Influential Oil-Well Sensors (Global SHAP)")
    fig.tight_layout()
    fig.savefig(figures_dir / "global_shap.png")
    plt.close(fig)
    saved.append("global_shap.png")

    # 3. Cross-Well Accuracy / Weighted F1
    pw = cross_well["per_well_results"]
    fig, ax = plt.subplots(figsize=(10.5, 4.5))
    ax.bar(
        range(len(pw)),
        [w["accuracy"] * 100 for w in pw],
        color=["#f59e0b" if w["split"] == "test" else "#0284c7" for w in pw],
    )
    ax.set_xticks(range(len(pw)))
    ax.set_xticklabels([w["well_id"] for w in pw], rotation=55, ha="right", fontsize=7.5)
    ax.set_ylim(0, 105)
    ax.set_ylabel("Unseen-Well Accuracy (%)")
    ax.set_title("Cross-Well Testing Accuracy Across All 40 Real Oil Wells")
    fig.tight_layout()
    fig.savefig(figures_dir / "cross_well_accuracy.png")
    plt.close(fig)
    saved.append("cross_well_accuracy.png")
    return saved


def _write_simple_report(summary: Dict[str, Any], report_path: Path) -> None:
    """Write a clear, viva-friendly automated evaluation report in Markdown."""
    ds = summary["dataset"]
    sp = summary["splits"]
    tm = summary["test_metrics"]
    cw = summary["cross_well"]
    ew = summary["early_warning"]
    lt = ew["lead_time_stats"]

    lines = [
        "# Evaluation Report — Explainable Oil-Well Early-Warning System",
        "",
        f"**Generated (UTC):** `{summary['evaluated_at_utc']}`  ",
        f"**ML Algorithm:** `{summary['model']['algorithm']}`  ",
        f"**Disclaimer:** `{summary['severity_disclaimer']}`",
        "",
        "## 1. Dataset Summary",
        f"- **Dataset:** {ds['name']} v{ds['version']} (real offshore oil wells only)",
        f"- **Distinct Oil Wells Used:** {ds['num_wells']} ({ds['num_recordings']} recordings, {ds['total_raw_observations']:,} raw 1-second readings)",
        f"- **Core Sensors Used ({len(ds['selected_sensors'])}):** `{', '.join(ds['selected_sensors'])}`",
        f"- **Features Extracted:** {ds['num_features']} ({ds['features_per_sensor']} simple statistical features per sensor: `mean_shift, std, min_shift, max_shift, change, deviation`)",
        f"- **Training Set:** {sp['train']['num_wells']} wells · {sp['train']['num_windows']:,} windows",
        f"- **Unseen Test Set:** {sp['test']['num_wells']} completely unseen wells · {sp['test']['num_windows']:,} windows",
        "",
        "## 2. Unseen Test Well Performance",
        f"- **Accuracy:** {tm['accuracy']*100:.2f}%",
        f"- **Precision (Macro):** {tm['precision']*100:.2f}%",
        f"- **Recall (Macro):** {tm['recall']*100:.2f}%",
        f"- **Macro F1-Score:** {tm['macro_f1']*100:.2f}% | **Weighted F1-Score:** {tm['weighted_f1']*100:.2f}%",
        f"- **False-Alarm Rate (Normal flagged as Abnormal):** {tm['false_alarm_rate']*100:.2f}%",
        f"- **Missed-Event Rate (Abnormal flagged as Normal):** {tm['missed_event_rate']*100:.2f}%",
        "",
        "## 3. Cross-Well Validation (5-Fold Across All 40 Real Wells)",
        f"- **Cross-Well Accuracy:** {cw['overall']['accuracy']*100:.2f}%",
        f"- **Cross-Well Macro F1:** {cw['overall']['macro_f1']*100:.2f}% | **Weighted F1:** {cw['overall']['weighted_f1']*100:.2f}%",
        f"- **Cross-Well False-Alarm Rate:** {cw['overall']['false_alarm_rate']*100:.2f}%",
        "",
        "## 4. Early-Warning & Detection Lead-Time Results (Unseen Test Recordings)",
        f"- **Abnormal Event Recordings Tested:** {ew['total_event_recordings']} (Normal-only recordings: {ew['total_normal_recordings']})",
        f"- **Detected Early (Before Steady-State Onset):** {ew['detected_early']}",
        f"- **Detected (Late or No Steady-State Onset Label):** {ew['detected_late'] + ew['detected_no_lead_time']}",
        f"- **Missed Events:** {ew['missed_events']}",
        f"- **False Critical Warnings on Normal Recordings:** {ew['false_warnings']} / {ew['total_normal_recordings']} ({ew['normal_false_alarm_rate']*100:.1f}%)",
        f"- **Measurable Early Lead Time (n={lt['count']}):** Mean = `{lt['mean_minutes']} min`, Median = `{lt['median_minutes']} min`, Min/Max = `{lt['min_seconds']}s` / `{lt['max_seconds']}s`",
        "",
        "## 5. Most Influential Sensors (Global SHAP)",
        "| Rank | Sensor | Group | Share of Influence (%) |",
        "|---:|---|---|---:|",
    ]
    for rank, s in enumerate(summary["global_shap"]["top_sensors"][:6], start=1):
        lines.append(f"| {rank} | {s['label']} | {s['group']} | {s['share_pct']:.1f}% |")

    lines.extend(
        [
            "",
            "## 6. Key Limitations",
            "- Real offshore wells differ in baseline pressure, temperature, and installed sensors, making unseen-well generalization inherently harder than testing on the same well.",
            "- Several 3W event classes only appear in 2-3 real wells, limiting cross-well recall for rare faults.",
            "- Detection lead time is calculated strictly when a recording contains both a pre-event baseline and a labeled steady-state onset; it is never guessed.",
            "- SHAP reflects model contribution, not physical causality, and the 0-100 Risk Score is a research indicator rather than an industrial safety threshold.",
        ]
    )
    report_path.write_text("\n".join(lines), encoding="utf-8")


def run_training_and_evaluation(config: Dict[str, Any] | None = None) -> Dict[str, Any]:
    """Run the complete simplified ML pipeline from raw 3W files to saved model and metrics."""
    t0 = time.perf_counter()
    config = config or load_config()
    dirs = ensure_dirs(config)

    sensor_meta: Dict[str, Dict[str, str]] = config["dataset"]["core_sensors"]
    selected_sensors = list(sensor_meta.keys())
    feature_names, feature_to_sensor = get_feature_names_and_map(selected_sensors)
    class_names = {int(k): str(v) for k, v in config["dataset"]["class_names"].items()}

    # 1. Discover unmodified real well recordings
    recordings, source_counts = discover_real_recordings(config)
    logger.info(
        "Step 1/5: Found %d real 3W recordings (excluded %d simulated, %d hand-drawn).",
        len(recordings),
        source_counts["SIMULATED"],
        source_counts["HAND_DRAWN"],
    )

    # 2. Clean, window, and extract 6 simple statistical features per sensor using threads
    #    (Threads avoid duplicating large DLLs like XGBoost on Windows laptops while pyarrow/numpy run in parallel)
    n_workers = max(1, min(4, os.cpu_count() or 4))
    logger.info("Step 2/5: Cleaning recordings & extracting 6 features/sensor across %d threads...", n_workers)
    tasks = [(rec, selected_sensors, config) for rec in recordings]
    rec_outputs = {}
    with ThreadPoolExecutor(max_workers=n_workers) as pool:
        futs = [pool.submit(_process_one_recording, t) for t in tasks]
        done = 0
        for fut in as_completed(futs):
            rec_id, m_df, X_r, d_r, timing, stats = fut.result()
            rec_outputs[rec_id] = (m_df, X_r, d_r, timing, stats)
            done += 1
            if done % 250 == 0 or done == len(recordings):
                logger.info("  Processed %d / %d recordings...", done, len(recordings))

    meta_list, X_list, dev_list = [], [], []
    recording_catalog: List[Dict[str, Any]] = []
    total_raw_rows = 0
    total_clean_rows = 0

    for rec in recordings:
        rec_id = rec["recording_id"]
        m_df, X_r, d_r, timing, stats = rec_outputs[rec_id]
        total_raw_rows += int(stats.get("raw_rows", 0))
        total_clean_rows += int(stats.get("clean_rows", 0))
        if timing is not None:
            dom = int(timing["dominant_event_class"])
            timing["dominant_event_name"] = class_names.get(dom, f"Event {dom}")
            recording_catalog.append(timing)
        if m_df is not None and X_r is not None and d_r is not None:
            meta_list.append(m_df)
            X_list.append(X_r)
            dev_list.append(d_r)

    full_meta = pd.concat(meta_list, ignore_index=True)
    X_all = np.vstack(X_list)
    dev_all = np.concatenate(dev_list)

    # 3. Strict well-wise Train / Unseen Test split (75% train wells, 25% completely unseen test wells)
    train_wells, test_wells = split_wells_train_test(
        full_meta,
        train_fraction=float(config["splitting"]["train_well_fraction"]),
        seed=int(config["project"]["random_seed"]),
    )
    well_to_split = {w: "train" for w in train_wells}
    well_to_split.update({w: "test" for w in test_wells})
    full_meta["split"] = full_meta["well_id"].map(well_to_split)

    # Ensure every test class exists in training wells
    train_classes = set(full_meta.loc[full_meta["split"] == "train", "target_class"].unique().tolist())
    keep_cls = full_meta["target_class"].isin(train_classes).to_numpy()
    full_meta = full_meta.loc[keep_cls].reset_index(drop=True)
    X_all = X_all[keep_cls]
    dev_all = dev_all[keep_cls]

    le = LabelEncoder()
    y_all = le.fit_transform(full_meta["target_class"].to_numpy())
    num_classes = len(le.classes_)
    normal_col = int(np.where(le.classes_ == 0)[0][0]) if 0 in le.classes_ else 0

    tr_mask = (full_meta["split"] == "train").to_numpy()
    te_mask = (full_meta["split"] == "test").to_numpy()

    X_train, y_train = X_all[tr_mask], y_all[tr_mask]
    X_test, y_test = X_all[te_mask], y_all[te_mask]
    test_meta = full_meta.loc[te_mask].reset_index(drop=True)
    test_devs = dev_all[te_mask]

    # 4. Train Two-Stage Hierarchical LightGBM + XGBoost Ensemble
    m_cfg = config.get("model", {})
    warn_thresh = float(m_cfg.get("warning_threshold", config["early_warning"].get("warning_threshold", 0.45)))
    aux_weight = float(config["dataset"].get("aux_sim_drawn_weight", 0.25))
    X_aux, y_aux = _load_aux_sim_drawn_abnormal_windows(config, selected_sensors, le)

    logger.info(
        "Step 3/5: Training Two-Stage Hierarchical LightGBM + XGBoost on %d train windows (%d wells)%s; testing on %d unseen windows (%d wells)...",
        len(X_train),
        len(train_wells),
        f" + {len(X_aux)} aux SIM/DRAWN Stage-2 windows" if X_aux is not None else "",
        len(X_test),
        len(test_wells),
    )
    t_tr = time.perf_counter()
    model = HierarchicalOilWellModel(
        num_classes=num_classes,
        normal_col=normal_col,
        warning_threshold=warn_thresh,
        random_seed=int(config["project"]["random_seed"]),
        s1_dropout_copies=int(m_cfg.get("s1_dropout_copies", 1)),
        s2_dropout_copies=int(m_cfg.get("s2_dropout_copies", 2)),
        s2_weight_power=float(m_cfg.get("s2_weight_power", 0.30)),
        s2_weight_cap=float(m_cfg.get("s2_weight_cap", 15.0)),
        n_estimators_lgb=int(m_cfg.get("n_estimators_lgb", 220)),
        n_estimators_xgb=int(m_cfg.get("n_estimators_xgb", 200)),
        n_sensors=len(selected_sensors),
        features_per_sensor=6,
    )
    model.fit(X_train, y_train, X_aux_abn=X_aux, y_aux_abn=y_aux, aux_weight=aux_weight)
    train_sec = round(time.perf_counter() - t_tr, 2)

    # Save trained Two-Stage Hierarchical model, label encoder, and feature config
    model.save(dirs["model_dir"])
    joblib.dump(le, dirs["prep_dir"] / "label_encoder.joblib")
    feature_config = {
        "selected_sensors": selected_sensors,
        "sensor_meta": sensor_meta,
        "feature_names": feature_names,
        "feature_to_sensor": feature_to_sensor,
        "features_per_sensor": 6,
        "num_features": len(feature_names),
        "classes": {
            str(i): {"class_id": int(orig), "name": class_names.get(int(orig), f"Event {orig}")}
            for i, orig in enumerate(le.classes_)
        },
    }
    with (dirs["prep_dir"] / "feature_config.json").open("w", encoding="utf-8") as f:
        json.dump(feature_config, f, indent=2)

    # Save processed metadata + catalog (compact, keeps raw files untouched)
    full_meta.to_parquet(dirs["processed_dir"] / "window_metadata.parquet", index=False)
    pd.DataFrame(X_all, columns=feature_names).to_parquet(
        dirs["processed_dir"] / "feature_matrix.parquet", index=False
    )

    for rec_item in recording_catalog:
        rec_item["split"] = well_to_split.get(rec_item["well_id"], "other")
    with (dirs["processed_dir"] / "recording_catalog.json").open("w", encoding="utf-8") as f:
        json.dump(recording_catalog, f, indent=2)

    # 5. Evaluate on Unseen Test Wells + Early-Warning + Global SHAP + 5-Fold Cross-Well Validation
    logger.info("Step 4/5: Evaluating on unseen test wells, early-warning lead time, and SHAP...")
    test_probs = model.predict_proba(X_test)
    test_metrics = compute_metrics(
        y_test, test_probs, le, class_names, normal_col, warning_threshold=warn_thresh
    )

    # Early-warning evaluation across unseen test recordings
    rec_timing_map = {r["recording_id"]: r for r in recording_catalog}
    ew_records = []
    for rec_id, grp in test_meta.groupby("recording_id", sort=False):
        idx = grp.index.to_numpy()
        order = np.argsort(grp["window_idx"].to_numpy())
        idx = idx[order]
        timing = rec_timing_map.get(str(rec_id), {"has_abnormal_event": False, "lead_time_eligible": False})
        ew = evaluate_early_warning_and_risk(
            timestamps_iso=test_meta.loc[idx, "window_end"].astype(str).tolist(),
            probs=test_probs[idx],
            normal_col_idx=normal_col,
            sensor_deviations=test_devs[idx],
            config=config,
            timing_info=timing,
        )
        ew_records.append(
            {
                "recording_id": str(rec_id),
                "well_id": str(test_meta.loc[idx[0], "well_id"]),
                "has_abnormal_event": bool(timing.get("has_abnormal_event", False)),
                "dominant_event_name": timing.get("dominant_event_name", "Normal Operation"),
                "outcome": ew["outcome"],
                "lead_time_available": ew["lead_time_available"],
                "lead_time_seconds": ew["lead_time_seconds"],
                "lead_time_minutes": ew["lead_time_minutes"],
                "lead_time_reason": ew["lead_time_reason"],
            }
        )

    ev_recs = [r for r in ew_records if r["has_abnormal_event"]]
    norm_recs = [r for r in ew_records if not r["has_abnormal_event"]]
    early_lt = [r["lead_time_seconds"] for r in ev_recs if r["lead_time_available"] and r["lead_time_seconds"] is not None and r["lead_time_seconds"] >= 0]
    early_warning_summary = {
        "total_recordings": len(ew_records),
        "total_event_recordings": len(ev_recs),
        "total_normal_recordings": len(norm_recs),
        "detected_early": sum(1 for r in ev_recs if r["outcome"] == "EARLY_DETECTED"),
        "detected_late": sum(1 for r in ev_recs if r["outcome"] == "LATE_DETECTED"),
        "detected_no_lead_time": sum(1 for r in ev_recs if r["outcome"] == "DETECTED_NO_LEAD_TIME"),
        "missed_events": sum(1 for r in ev_recs if r["outcome"] == "MISSED_EVENT"),
        "false_warnings": sum(1 for r in norm_recs if r["outcome"] == "FALSE_ALARM"),
        "normal_false_alarm_rate": round(
            sum(1 for r in norm_recs if r["outcome"] == "FALSE_ALARM") / max(1, len(norm_recs)), 4
        ),
        "lead_time_stats": {
            "count": len(early_lt),
            "mean_seconds": round(float(np.mean(early_lt)), 1) if early_lt else None,
            "median_seconds": round(float(np.median(early_lt)), 1) if early_lt else None,
            "min_seconds": round(float(np.min(early_lt)), 1) if early_lt else None,
            "max_seconds": round(float(np.max(early_lt)), 1) if early_lt else None,
            "mean_minutes": round(float(np.mean(early_lt)) / 60.0, 2) if early_lt else None,
            "median_minutes": round(float(np.median(early_lt)) / 60.0, 2) if early_lt else None,
        },
    }

    # Global SHAP on unseen test windows
    shap_explainer = SimpleShapExplainer(
        model, feature_names, feature_to_sensor, sensor_meta, normal_col=normal_col
    )
    global_shap = shap_explainer.compute_global_importance(
        X_test,
        max_samples=int(config["explainability"].get("global_shap_samples", 1200)),
        seed=int(config["project"]["random_seed"]),
    )

    # 5-Fold Cross-Well Validation across all distinct REAL oil wells
    logger.info("Step 5/5: Running 5-fold Cross-Well Validation across all %d real wells...", full_meta["well_id"].nunique())
    n_folds = min(int(config["splitting"].get("cross_well_folds", 5)), int(full_meta["well_id"].nunique()))
    gkf = GroupKFold(n_splits=n_folds)
    oof_probs = np.zeros((len(full_meta), num_classes), dtype=np.float64)
    fold_results = []

    for f_idx, (tr_i, te_i) in enumerate(gkf.split(X_all, y_all, full_meta["well_id"].to_numpy())):
        fm = HierarchicalOilWellModel(
            num_classes=num_classes,
            normal_col=normal_col,
            warning_threshold=warn_thresh,
            random_seed=int(config["project"]["random_seed"]) + f_idx + 1,
            s1_dropout_copies=int(m_cfg.get("s1_dropout_copies", 1)),
            s2_dropout_copies=1,  # keep 5-fold CV fast on laptop while preserving NaN robustness
            s2_weight_power=float(m_cfg.get("s2_weight_power", 0.30)),
            s2_weight_cap=float(m_cfg.get("s2_weight_cap", 15.0)),
            n_estimators_lgb=int(m_cfg.get("n_estimators_lgb", 220)),
            n_estimators_xgb=int(m_cfg.get("n_estimators_xgb", 200)),
            n_sensors=len(selected_sensors),
            features_per_sensor=6,
        )
        fm.fit(X_all[tr_i], y_all[tr_i], X_aux_abn=X_aux, y_aux_abn=y_aux, aux_weight=aux_weight)
        fp = fm.predict_proba(X_all[te_i])

        oof_probs[te_i] = fp
        f_met = compute_metrics(
            y_all[te_i], fp, le, class_names, normal_col, warning_threshold=warn_thresh
        )
        fold_results.append(
            {
                "fold": f_idx + 1,
                "num_test_wells": int(full_meta.iloc[te_i]["well_id"].nunique()),
                "num_test_windows": int(len(te_i)),
                "accuracy": f_met["accuracy"],
                "macro_f1": f_met["macro_f1"],
                "weighted_f1": f_met["weighted_f1"],
                "false_alarm_rate": f_met["false_alarm_rate"],
            }
        )

    oof_overall = compute_metrics(
        y_all, oof_probs, le, class_names, normal_col, warning_threshold=warn_thresh
    )
    per_well = []
    for wid, grp in full_meta.groupby("well_id"):
        w_i = grp.index.to_numpy()
        yw_t = y_all[w_i]
        yw_p = predict_from_probs(oof_probs[w_i], normal_col=normal_col, warning_threshold=warn_thresh)
        pres = sorted(np.unique(yw_t).tolist())
        per_well.append(
            {
                "well_id": str(wid),
                "split": well_to_split.get(str(wid), "other"),
                "num_recordings": int(grp["recording_id"].nunique()),
                "num_windows": int(len(w_i)),
                "accuracy": round(float(accuracy_score(yw_t, yw_p)), 4),
                "weighted_f1": round(float(f1_score(yw_t, yw_p, labels=pres, average="weighted", zero_division=0)), 4),
            }
        )
    per_well.sort(key=lambda x: x["well_id"])

    cross_well_summary = {
        "n_folds": n_folds,
        "total_wells": int(full_meta["well_id"].nunique()),
        "overall": oof_overall,
        "folds": fold_results,
        "per_well_results": per_well,
    }

    figures = _save_simple_figures(test_metrics, global_shap, cross_well_summary, dirs["figures_dir"])

    summary = {
        "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
        "model": {
            "algorithm": model.algorithm_name,
            "xgboost_version": xgb.__version__,
            "lightgbm_version": lgb.__version__,
            "training_seconds": train_sec,
            "aux_sim_drawn_windows": int(len(X_aux)) if X_aux is not None else 0,
            "hyperparameters": model.get_hyperparameters(),
        },
        "dataset": {
            "name": config["dataset"]["name"],
            "version": config["dataset"]["version"],
            "source_uci_url": config["dataset"]["source_uci_url"],
            "figshare_doi": f"https://doi.org/{config['dataset']['figshare_doi']}",
            "num_wells": int(full_meta["well_id"].nunique()),
            "num_recordings": len(recording_catalog),
            "total_raw_observations": total_raw_rows,
            "total_clean_observations": total_clean_rows,
            "selected_sensors": selected_sensors,
            "features_per_sensor": 6,
            "num_features": len(feature_names),
            "window_size_seconds": config["windowing"]["window_size_seconds"],
            "step_size_seconds": config["windowing"]["step_size_seconds"],
        },
        "splits": {
            "train": {
                "num_wells": len(train_wells),
                "wells": train_wells,
                "num_windows": int(len(X_train)),
            },
            "test": {
                "num_wells": len(test_wells),
                "wells": test_wells,
                "num_windows": int(len(X_test)),
            },
        },
        "test_metrics": test_metrics,
        "cross_well": cross_well_summary,
        "early_warning": early_warning_summary,
        "global_shap": global_shap,
        "severity_disclaimer": config["severity"]["disclaimer"],
        "generated_figures": figures,
    }

    with (dirs["metrics_dir"] / "evaluation_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    with (dirs["meta_dir"] / "model_metadata.json").open("w", encoding="utf-8") as f:
        json.dump(
            {
                "trained_at_utc": summary["evaluated_at_utc"],
                "algorithm": summary["model"]["algorithm"],
                "dataset_version": config["dataset"]["version"],
                "num_wells": summary["dataset"]["num_wells"],
                "train_wells": train_wells,
                "test_wells": test_wells,
                "num_sensors": len(selected_sensors),
                "num_features": len(feature_names),
                "test_accuracy": test_metrics["accuracy"],
                "test_macro_f1": test_metrics["macro_f1"],
                "cross_well_accuracy": oof_overall["accuracy"],
                "cross_well_macro_f1": oof_overall["macro_f1"],
            },
            f,
            indent=2,
        )
    _write_simple_report(summary, dirs["report_dir"] / "validation_report.md")

    elapsed = round(time.perf_counter() - t0, 1)
    logger.info(
        "DONE in %.1fs | Unseen Test Acc=%.4f, Macro F1=%.4f, FPR=%.4f | Cross-Well Acc=%.4f, Macro F1=%.4f",
        elapsed,
        test_metrics["accuracy"],
        test_metrics["macro_f1"],
        test_metrics["false_alarm_rate"],
        oof_overall["accuracy"],
        oof_overall["macro_f1"],
    )
    return summary


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    run_training_and_evaluation()
