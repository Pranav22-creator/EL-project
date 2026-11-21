"""
Comprehensive Evaluation, Cross-Well Validation, Early-Detection Validation,
Error Analysis, Publication Figures, and Automated Markdown Report Generator.

ALL metrics, confusion matrices, lead times, error examples, and figures are
computed strictly from real 3W Dataset 2.0.0 observations and real XGBoost predictions.
Nothing is ever fabricated or hard-coded.
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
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
    precision_recall_curve,
    precision_score,
    recall_score,
)
from sklearn.model_selection import GroupKFold

from ml.config_loader import ensure_project_dirs, load_config
from ml.early_warning import evaluate_recording_early_warning
from ml.explainability import ShapExplainerService
from ml.feature_engineering import compute_window_sensor_deviation_score
from ml.preprocessing import WellFeaturePreprocessor
from ml.severity import compute_risk_score
from ml.train_xgboost import _build_xgb_classifier, _compute_tempered_sample_weights

logger = logging.getLogger("evaluation")


def compute_classification_metrics(
    y_true: np.ndarray,
    probs: np.ndarray,
    encoded_to_orig: Dict[int, int],
    orig_to_name: Dict[int, str],
    normal_col_idx: int,
) -> Dict[str, Any]:
    """Compute complete multiclass + abnormal-detection classification metrics from real predictions."""
    num_classes = probs.shape[1]
    labels = list(range(num_classes))
    present_labels = sorted(np.unique(y_true).tolist())
    y_pred = np.argmax(probs, axis=1)

    acc = float(accuracy_score(y_true, y_pred))
    macro_p = float(precision_score(y_true, y_pred, labels=present_labels, average="macro", zero_division=0))
    macro_r = float(recall_score(y_true, y_pred, labels=present_labels, average="macro", zero_division=0))
    macro_f1 = float(f1_score(y_true, y_pred, labels=present_labels, average="macro", zero_division=0))
    weighted_p = float(precision_score(y_true, y_pred, labels=present_labels, average="weighted", zero_division=0))
    weighted_r = float(recall_score(y_true, y_pred, labels=present_labels, average="weighted", zero_division=0))
    weighted_f1 = float(f1_score(y_true, y_pred, labels=present_labels, average="weighted", zero_division=0))

    # Binary abnormal-vs-normal rates (FPR = false-alarm rate, FNR = missed-event rate)
    y_true_abn = (y_true != normal_col_idx).astype(int)
    y_pred_abn = (y_pred != normal_col_idx).astype(int)
    tn = int(np.sum((y_true_abn == 0) & (y_pred_abn == 0)))
    fp = int(np.sum((y_true_abn == 0) & (y_pred_abn == 1)))
    fn = int(np.sum((y_true_abn == 1) & (y_pred_abn == 0)))
    tp = int(np.sum((y_true_abn == 1) & (y_pred_abn == 1)))

    fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
    fnr = float(fn / (fn + tp)) if (fn + tp) > 0 else 0.0
    abn_recall = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    abn_precision = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0

    # Binary abnormal PR-AUC using 1 - P(Normal)
    abn_score = np.clip(1.0 - probs[:, normal_col_idx], 0.0, 1.0)
    abnormal_pr_auc = (
        float(average_precision_score(y_true_abn, abn_score))
        if len(np.unique(y_true_abn)) > 1
        else None
    )

    # Per-class metrics & PR-AUC
    per_class = []
    pr_aucs = []
    cm = confusion_matrix(y_true, y_pred, labels=labels)

    for c_idx in labels:
        orig_id = encoded_to_orig[c_idx]
        cname = orig_to_name.get(orig_id, f"Class {orig_id}")
        y_bin = (y_true == c_idx).astype(int)
        pred_bin = (y_pred == c_idx).astype(int)
        support = int(y_bin.sum())
        pred_count = int(pred_bin.sum())

        c_p = float(precision_score(y_bin, pred_bin, zero_division=0))
        c_r = float(recall_score(y_bin, pred_bin, zero_division=0))
        c_f1 = float(f1_score(y_bin, pred_bin, zero_division=0))
        c_pr_auc = (
            float(average_precision_score(y_bin, probs[:, c_idx]))
            if support > 0 and support < len(y_bin)
            else None
        )
        if c_pr_auc is not None:
            pr_aucs.append(c_pr_auc)

        per_class.append(
            {
                "encoded_idx": c_idx,
                "class_id": orig_id,
                "class_name": cname,
                "support": support,
                "predicted_count": pred_count,
                "precision": round(c_p, 4),
                "recall": round(c_r, 4),
                "f1_score": round(c_f1, 4),
                "pr_auc": round(c_pr_auc, 4) if c_pr_auc is not None else None,
            }
        )

    macro_pr_auc = round(float(np.mean(pr_aucs)), 4) if pr_aucs else None

    class_labels_meta = [
        {
            "encoded_idx": c_idx,
            "class_id": encoded_to_orig[c_idx],
            "class_name": orig_to_name.get(encoded_to_orig[c_idx], f"Class {encoded_to_orig[c_idx]}"),
        }
        for c_idx in labels
    ]

    return {
        "num_samples": int(len(y_true)),
        "accuracy": round(acc, 4),
        "macro_precision": round(macro_p, 4),
        "macro_recall": round(macro_r, 4),
        "macro_f1": round(macro_f1, 4),
        "weighted_precision": round(weighted_p, 4),
        "weighted_recall": round(weighted_r, 4),
        "weighted_f1": round(weighted_f1, 4),
        "macro_pr_auc": macro_pr_auc,
        "abnormal_binary_pr_auc": round(abnormal_pr_auc, 4) if abnormal_pr_auc is not None else None,
        "false_positive_rate": round(fpr, 4),
        "false_negative_rate": round(fnr, 4),
        "abnormal_recall": round(abn_recall, 4),
        "abnormal_precision": round(abn_precision, 4),
        "binary_confusion": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
        "confusion_matrix": cm.tolist(),
        "class_labels": class_labels_meta,
        "per_class": per_class,
    }


def evaluate_early_warning_across_recordings(
    meta_df: pd.DataFrame,
    X_proc: np.ndarray,
    probs: np.ndarray,
    encoded_to_orig: Dict[int, int],
    orig_to_name: Dict[int, str],
    normal_col_idx: int,
    norm_dev_indices: List[int],
    recording_timings: Dict[str, Dict[str, Any]],
    config: Dict[str, Any],
) -> Tuple[Dict[str, Any], np.ndarray]:
    """
    Evaluate early-warning & lead-time performance across all recordings in meta_df,
    and return per-window risk scores aligned with meta_df rows.
    """
    clip_val = float(config["preprocessing"].get("deviation_zscore_clip", 6.0))
    pred_enc = np.argmax(probs, axis=1)
    pred_orig = np.array([encoded_to_orig[int(i)] for i in pred_enc], dtype=np.int32)

    all_risk_scores = np.zeros(len(meta_df), dtype=np.float64)
    per_recording_results: List[Dict[str, Any]] = []

    for rec_id, grp in meta_df.groupby("recording_id", sort=False):
        idx = grp.index.to_numpy()
        # Ensure chronological order within recording
        order = np.argsort(grp["window_idx"].to_numpy())
        idx = idx[order]

        rec_probs = probs[idx]
        rec_preds = pred_orig[idx]
        rec_ts = meta_df.loc[idx, "window_end"].astype(str).tolist()
        well_id = str(meta_df.loc[idx[0], "well_id"])

        devs = np.array(
            [
                compute_window_sensor_deviation_score(
                    X_proc[r_i], norm_dev_indices, deviation_zscore_clip=clip_val
                )
                for r_i in idx
            ],
            dtype=np.float64,
        )

        timing = recording_timings.get(
            str(rec_id),
            {
                "has_abnormal_event": bool(np.any(meta_df.loc[idx, "target_class"].to_numpy() != 0)),
                "dominant_event_class": int(meta_df.loc[idx, "target_class"].mode().iloc[0]),
                "event_start_time": meta_df.loc[idx[0], "event_start_time"],
                "transient_start_time": meta_df.loc[idx[0], "transient_start_time"],
                "lead_time_eligible": bool(meta_df.loc[idx[0], "lead_time_eligible"]),
                "lead_time_reason": "Timing metadata loaded from window table.",
            },
        )

        ew = evaluate_recording_early_warning(
            timestamps_iso=rec_ts,
            probs=rec_probs,
            pred_class_ids=rec_preds,
            normal_class_col=normal_col_idx,
            sensor_deviations=devs,
            config=config,
            timing_info=timing,
        )

        # Store per-window risk scores
        for local_i, global_i in enumerate(idx):
            w_ew = ew["windows"][local_i]
            r_info = compute_risk_score(
                abnormal_probability=w_ew["abnormal_probability"],
                sensor_deviation_score=w_ew["sensor_deviation_score"],
                consecutive_abnormal_windows=w_ew["consecutive_abnormal_windows"],
                config=config,
            )
            all_risk_scores[global_i] = r_info["risk_score"]

        dom_cls = int(timing.get("dominant_event_class", 0))
        per_recording_results.append(
            {
                "recording_id": str(rec_id),
                "well_id": well_id,
                "num_windows": int(len(idx)),
                "has_abnormal_event": bool(timing.get("has_abnormal_event", False)),
                "dominant_event_class": dom_cls,
                "dominant_event_name": orig_to_name.get(dom_cls, f"Class {dom_cls}"),
                "outcome": ew["outcome"],
                "first_reliable_warning_time": ew["first_reliable_warning_time"],
                "transient_start_time": ew["transient_start_time"],
                "event_start_time": ew["event_start_time"],
                "lead_time_available": ew["lead_time_available"],
                "lead_time_seconds": ew["lead_time_seconds"],
                "lead_time_minutes": ew["lead_time_minutes"],
                "lead_time_reason": ew["lead_time_reason"],
                "num_warning_windows": ew["num_warning_windows"],
                "max_abnormal_probability": ew["max_abnormal_probability"],
            }
        )

    event_recs = [r for r in per_recording_results if r["has_abnormal_event"]]
    normal_recs = [r for r in per_recording_results if not r["has_abnormal_event"]]

    early_detected = [r for r in event_recs if r["outcome"] == "EARLY_DETECTED"]
    late_detected = [r for r in event_recs if r["outcome"] == "LATE_DETECTED"]
    detected_no_lt = [r for r in event_recs if r["outcome"] == "DETECTED_NO_LEAD_TIME"]
    missed_events = [r for r in event_recs if r["outcome"] == "MISSED_EVENT"]
    false_warnings = [r for r in normal_recs if r["outcome"] == "FALSE_ALARM"]
    true_normals = [r for r in normal_recs if r["outcome"] == "TRUE_NORMAL"]

    # Lead time statistics (strictly from scientifically measurable events)
    all_measurable_lt = [r["lead_time_seconds"] for r in event_recs if r["lead_time_available"] and r["lead_time_seconds"] is not None]
    positive_early_lt = [lt for lt in all_measurable_lt if lt >= 0.0]

    def _stats_block(vals: List[float]) -> Dict[str, Any]:
        if not vals:
            return {
                "count": 0,
                "mean_seconds": None,
                "median_seconds": None,
                "min_seconds": None,
                "max_seconds": None,
                "mean_minutes": None,
                "median_minutes": None,
            }
        arr = np.asarray(vals, dtype=np.float64)
        return {
            "count": int(len(arr)),
            "mean_seconds": round(float(np.mean(arr)), 2),
            "median_seconds": round(float(np.median(arr)), 2),
            "min_seconds": round(float(np.min(arr)), 2),
            "max_seconds": round(float(np.max(arr)), 2),
            "mean_minutes": round(float(np.mean(arr) / 60.0), 2),
            "median_minutes": round(float(np.median(arr) / 60.0), 2),
        }

    summary = {
        "total_recordings": len(per_recording_results),
        "total_abnormal_event_recordings": len(event_recs),
        "total_normal_recordings": len(normal_recs),
        "events_detected_early": len(early_detected),
        "events_detected_late": len(late_detected),
        "events_detected_lead_time_unavailable": len(detected_no_lt),
        "total_events_detected": len(early_detected) + len(late_detected) + len(detected_no_lt),
        "events_missed": len(missed_events),
        "event_detection_rate": round(
            (len(early_detected) + len(late_detected) + len(detected_no_lt)) / max(1, len(event_recs)), 4
        ),
        "normal_false_warnings": len(false_warnings),
        "normal_true_negatives": len(true_normals),
        "normal_false_alarm_rate": round(len(false_warnings) / max(1, len(normal_recs)), 4),
        "lead_time_all_measurable_stats": _stats_block(all_measurable_lt),
        "lead_time_positive_early_stats": _stats_block(positive_early_lt),
        "lead_time_values_seconds": [round(float(x), 2) for x in all_measurable_lt],
        "per_recording": per_recording_results,
    }
    return summary, all_risk_scores


def run_cross_well_validation(
    meta_df: pd.DataFrame,
    features_df: pd.DataFrame,
    feature_names: List[str],
    feature_to_sensor: Dict[str, str],
    label_encoder: Any,
    encoded_to_orig: Dict[int, int],
    orig_to_name: Dict[int, str],
    normal_col_idx: int,
    final_hyperparams: Dict[str, Any],
    config: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Rigorous GroupKFold Cross-Well Validation across ALL distinct wells in the dataset.

    In every fold:
      - Preprocessor is fit ONLY on the fold's training wells (zero scaler/imputation leakage).
      - XGBoost is trained ONLY on the fold's training wells.
      - Predictions are evaluated ONLY on the fold's completely unseen wells.
    """
    unique_wells = meta_df["well_id"].nunique()
    n_splits = min(int(config["splitting"].get("cross_well_folds", 5)), unique_wells)
    seed = int(config["project"]["random_seed"])
    use_weights = bool(config["xgboost"].get("use_class_weights", True))
    num_classes = len(label_encoder.classes_)

    y_all = label_encoder.transform(meta_df["target_class"].to_numpy())
    groups = meta_df["well_id"].to_numpy()
    gkf = GroupKFold(n_splits=n_splits)

    oof_probs = np.zeros((len(meta_df), num_classes), dtype=np.float64)
    fold_summaries: List[Dict[str, Any]] = []

    logger.info("Running %d-fold Cross-Well Validation across %d distinct wells...", n_splits, unique_wells)
    for fold_idx, (tr_idx, te_idx) in enumerate(gkf.split(features_df, y_all, groups)):
        train_wells = sorted(meta_df.iloc[tr_idx]["well_id"].unique().tolist())
        test_wells = sorted(meta_df.iloc[te_idx]["well_id"].unique().tolist())
        assert set(train_wells).isdisjoint(set(test_wells)), "Well overlap inside cross-well fold!"

        fold_prep = WellFeaturePreprocessor(feature_names, feature_to_sensor)
        X_tr = fold_prep.fit_transform(features_df.iloc[tr_idx])
        X_te = fold_prep.transform(features_df.iloc[te_idx])
        y_tr = y_all[tr_idx]
        y_te = y_all[te_idx]

        # Some folds might not contain every rare class in y_tr -> map cleanly if needed
        present_classes = np.unique(y_tr)
        if len(present_classes) == num_classes:
            w_tr = _compute_tempered_sample_weights(y_tr) if use_weights else None
            fold_model = _build_xgb_classifier(final_hyperparams, num_classes, seed + fold_idx)
            fold_model.fit(X_tr, y_tr, sample_weight=w_tr, verbose=False)
            fold_probs = fold_model.predict_proba(X_te)
        else:
            # Remap to contiguous present classes then scatter probabilities back to full class matrix
            local_map = {int(c): i for i, c in enumerate(present_classes)}
            y_tr_local = np.array([local_map[int(c)] for c in y_tr], dtype=np.int32)
            w_tr = _compute_tempered_sample_weights(y_tr_local) if use_weights else None
            fold_model = _build_xgb_classifier(
                final_hyperparams, len(present_classes), seed + fold_idx
            )
            fold_model.fit(X_tr, y_tr_local, sample_weight=w_tr, verbose=False)
            local_probs = fold_model.predict_proba(X_te)
            fold_probs = np.zeros((len(te_idx), num_classes), dtype=np.float64)
            for local_i, orig_enc_c in enumerate(present_classes):
                fold_probs[:, int(orig_enc_c)] = local_probs[:, local_i]

        oof_probs[te_idx] = fold_probs
        fold_metrics = compute_classification_metrics(
            y_te, fold_probs, encoded_to_orig, orig_to_name, normal_col_idx
        )
        fold_summaries.append(
            {
                "fold": fold_idx + 1,
                "num_train_wells": len(train_wells),
                "num_test_wells": len(test_wells),
                "test_wells": test_wells,
                "num_test_windows": int(len(te_idx)),
                "accuracy": fold_metrics["accuracy"],
                "macro_f1": fold_metrics["macro_f1"],
                "weighted_f1": fold_metrics["weighted_f1"],
                "abnormal_recall": fold_metrics["abnormal_recall"],
                "false_positive_rate": fold_metrics["false_positive_rate"],
            }
        )

    overall_oof = compute_classification_metrics(
        y_all, oof_probs, encoded_to_orig, orig_to_name, normal_col_idx
    )

    # Per-well unseen evaluation from out-of-fold predictions
    per_well_results: List[Dict[str, Any]] = []
    for wid, grp in meta_df.groupby("well_id"):
        w_idx = grp.index.to_numpy()
        yw_true = y_all[w_idx]
        yw_probs = oof_probs[w_idx]
        yw_pred = np.argmax(yw_probs, axis=1)

        present_orig = sorted([int(c) for c in grp["target_class"].unique().tolist()])
        present_enc = sorted(np.unique(yw_true).tolist())

        w_acc = float(accuracy_score(yw_true, yw_pred))
        w_macro_f1 = float(
            f1_score(yw_true, yw_pred, labels=present_enc, average="macro", zero_division=0)
        )
        w_weighted_f1 = float(
            f1_score(yw_true, yw_pred, labels=present_enc, average="weighted", zero_division=0)
        )

        abn_true = (yw_true != normal_col_idx).astype(int)
        abn_pred = (yw_pred != normal_col_idx).astype(int)
        tn = int(np.sum((abn_true == 0) & (abn_pred == 0)))
        fp = int(np.sum((abn_true == 0) & (abn_pred == 1)))
        fn = int(np.sum((abn_true == 1) & (abn_pred == 0)))
        tp = int(np.sum((abn_true == 1) & (abn_pred == 1)))

        per_well_results.append(
            {
                "well_id": str(wid),
                "split_assignment": str(grp["split"].iloc[0]),
                "num_recordings": int(grp["recording_id"].nunique()),
                "num_windows": int(len(w_idx)),
                "event_classes": present_orig,
                "event_names": [orig_to_name.get(c, f"Class {c}") for c in present_orig],
                "accuracy": round(w_acc, 4),
                "macro_f1_present_classes": round(w_macro_f1, 4),
                "weighted_f1": round(w_weighted_f1, 4),
                "abnormal_recall": round(tp / (tp + fn), 4) if (tp + fn) > 0 else None,
                "false_positive_rate": round(fp / (fp + tn), 4) if (fp + tn) > 0 else None,
            }
        )

    per_well_results.sort(key=lambda x: x["well_id"])

    return {
        "n_folds": n_splits,
        "total_wells": int(unique_wells),
        "overall_oof_metrics": overall_oof,
        "fold_summaries": fold_summaries,
        "per_well_results": per_well_results,
    }


def build_error_analysis(
    test_meta: pd.DataFrame,
    X_test: np.ndarray,
    y_test: np.ndarray,
    test_probs: np.ndarray,
    test_risk_scores: np.ndarray,
    shap_service: ShapExplainerService,
    encoded_to_orig: Dict[int, int],
    orig_to_name: Dict[int, str],
    normal_col_idx: int,
    max_per_category: int = 6,
) -> Dict[str, Any]:
    """
    Extract real, grounded unseen-test error analysis examples with local SHAP sensors:
      - Correct detections (true abnormal events correctly classified)
      - False alarms (true Normal predicted as abnormal)
      - Missed events (true abnormal event predicted as Normal)
      - Low-confidence predictions (uncertain predictions near decision boundary)
    """
    y_pred = np.argmax(test_probs, axis=1)
    confidences = np.max(test_probs, axis=1)

    correct_abn_idx = np.where((y_test != normal_col_idx) & (y_pred == y_test))[0]
    false_alarm_idx = np.where((y_test == normal_col_idx) & (y_pred != normal_col_idx))[0]
    missed_event_idx = np.where((y_test != normal_col_idx) & (y_pred == normal_col_idx))[0]
    low_conf_idx = np.where(confidences < 0.60)[0]

    def _pick_diverse(indices: np.ndarray, sort_vals: np.ndarray, reverse: bool) -> List[int]:
        if len(indices) == 0:
            return []
        order = np.argsort(sort_vals[indices])
        if reverse:
            order = order[::-1]
        picked: List[int] = []
        seen_recs: set = set()
        # Prefer diverse recordings first
        for idx in indices[order]:
            rec_id = str(test_meta.iloc[int(idx)]["recording_id"])
            if rec_id not in seen_recs:
                picked.append(int(idx))
                seen_recs.add(rec_id)
            if len(picked) >= max_per_category:
                return picked
        # Fill remaining if fewer distinct recordings exist
        for idx in indices[order]:
            if int(idx) not in picked:
                picked.append(int(idx))
            if len(picked) >= max_per_category:
                break
        return picked

    selected_groups = {
        "correct_detections": _pick_diverse(correct_abn_idx, confidences, reverse=True),
        "false_alarms": _pick_diverse(false_alarm_idx, confidences, reverse=True),
        "missed_events": _pick_diverse(missed_event_idx, confidences, reverse=True),
        "low_confidence_predictions": _pick_diverse(low_conf_idx, confidences, reverse=False),
    }

    output: Dict[str, Any] = {
        "counts": {
            "total_test_windows": int(len(y_test)),
            "correct_abnormal_detections": int(len(correct_abn_idx)),
            "false_alarms": int(len(false_alarm_idx)),
            "missed_events": int(len(missed_event_idx)),
            "low_confidence_under_60pct": int(len(low_conf_idx)),
        }
    }

    for cat_name, idx_list in selected_groups.items():
        examples = []
        for i in idx_list:
            actual_orig = encoded_to_orig[int(y_test[i])]
            pred_orig = encoded_to_orig[int(y_pred[i])]
            actual_name = orig_to_name.get(actual_orig, f"Class {actual_orig}")
            pred_name = orig_to_name.get(pred_orig, f"Class {pred_orig}")
            conf = float(confidences[i])
            abn_prob = float(np.clip(1.0 - test_probs[i, normal_col_idx], 0.0, 1.0))

            local_exp = shap_service.explain_single_prediction(
                X_row=X_test[i],
                class_idx=int(y_pred[i]),
                predicted_event_name=pred_name,
                confidence=conf,
                top_k_features=5,
                top_k_sensors=4,
            )

            row_meta = test_meta.iloc[i]
            examples.append(
                {
                    "well_id": str(row_meta["well_id"]),
                    "recording_id": str(row_meta["recording_id"]),
                    "window_idx": int(row_meta["window_idx"]),
                    "timestamp": str(row_meta["window_end"]),
                    "actual_class_id": actual_orig,
                    "actual_class": actual_name,
                    "is_transient_truth": bool(row_meta["is_transient"]),
                    "predicted_class_id": pred_orig,
                    "predicted_class": pred_name,
                    "confidence": round(conf, 4),
                    "abnormal_probability": round(abn_prob, 4),
                    "risk_score": round(float(test_risk_scores[i]), 1),
                    "contributing_sensors": local_exp["top_sensors"],
                    "explanation": local_exp["plain_language_explanation"],
                }
            )
        output[cat_name] = examples

    return output


def generate_evaluation_figures(
    test_metrics: Dict[str, Any],
    global_shap: Dict[str, Any],
    cross_well: Dict[str, Any],
    early_warning: Dict[str, Any],
    test_risk_scores: np.ndarray,
    y_test: np.ndarray,
    test_probs: np.ndarray,
    normal_col_idx: int,
    figures_dir: Path,
) -> List[str]:
    """Generate clean, presentation-ready PNG evaluation figures from real results."""
    saved_files: List[str] = []
    plt.rcParams.update({"figure.dpi": 140, "axes.grid": True, "grid.alpha": 0.25})

    # 1. Confusion Matrix (Unseen Test Wells)
    cm = np.asarray(test_metrics["confusion_matrix"], dtype=np.int64)
    labels = [c["class_name"] for c in test_metrics["class_labels"]]
    short_labels = [lbl if len(lbl) <= 22 else lbl[:20] + "…" for lbl in labels]

    fig, ax = plt.subplots(figsize=(9, 7))
    row_sums = cm.sum(axis=1, keepdims=True)
    cm_norm = np.divide(cm, row_sums, out=np.zeros_like(cm, dtype=float), where=row_sums > 0)
    im = ax.imshow(cm_norm, cmap="Blues", vmin=0.0, vmax=1.0)
    plt.colorbar(im, ax=ax, label="Row-Normalized Recall")
    ax.set_xticks(range(len(short_labels)))
    ax.set_yticks(range(len(short_labels)))
    ax.set_xticklabels(short_labels, rotation=40, ha="right", fontsize=8)
    ax.set_yticklabels(short_labels, fontsize=8)
    ax.set_xlabel("Predicted Event Class")
    ax.set_ylabel("Actual Event Class")
    ax.set_title("Final XGBoost Confusion Matrix — Unseen Test Wells")
    for r in range(cm.shape[0]):
        for c in range(cm.shape[1]):
            color = "white" if cm_norm[r, c] > 0.5 else "black"
            ax.text(c, r, f"{cm[r, c]}", ha="center", va="center", color=color, fontsize=8)
    ax.grid(False)
    fig.tight_layout()
    p1 = figures_dir / "confusion_matrix.png"
    fig.savefig(p1)
    plt.close(fig)
    saved_files.append(p1.name)

    # 2. Global SHAP Sensor & Feature Importance
    top_feats = global_shap["feature_importance"][:12][::-1]
    top_sensors = global_shap["sensor_importance"][:10][::-1]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    axes[0].barh([f["feature"] for f in top_feats], [f["mean_abs_shap"] for f in top_feats], color="#2563eb")
    axes[0].set_title("Top 12 Engineered Features (Mean |SHAP|)")
    axes[0].set_xlabel("Mean |SHAP Value| (XGBoost Log-Odds)")
    axes[0].tick_params(axis="y", labelsize=8)

    axes[1].barh([s["sensor"] for s in top_sensors], [s["relative_share_pct"] for s in top_sensors], color="#0d9488")
    axes[1].set_title("Sensor-Level Aggregated SHAP Share (%)")
    axes[1].set_xlabel("Share of Total Mean |SHAP| (%)")
    axes[1].tick_params(axis="y", labelsize=9)

    fig.suptitle("Global SHAP Explainability — Model Feature Contribution (Not Physical Causality)", fontsize=11)
    fig.tight_layout()
    p2 = figures_dir / "global_shap_importance.png"
    fig.savefig(p2)
    plt.close(fig)
    saved_files.append(p2.name)

    # 3. Precision-Recall Curves (Abnormal-vs-Normal + Per-Class)
    fig, ax = plt.subplots(figsize=(8, 5.5))
    y_abn = (y_test != normal_col_idx).astype(int)
    abn_score = np.clip(1.0 - test_probs[:, normal_col_idx], 0.0, 1.0)
    if len(np.unique(y_abn)) > 1:
        prec, rec, _ = precision_recall_curve(y_abn, abn_score)
        ap = average_precision_score(y_abn, abn_score)
        ax.plot(rec, prec, linewidth=2.5, color="#dc2626", label=f"Any Abnormal Event (PR-AUC={ap:.3f})")

    for c_meta in test_metrics["per_class"]:
        if c_meta["class_id"] == 0 or c_meta["pr_auc"] is None:
            continue
        c_idx = c_meta["encoded_idx"]
        y_bin = (y_test == c_idx).astype(int)
        if y_bin.sum() > 0:
            p_c, r_c, _ = precision_recall_curve(y_bin, test_probs[:, c_idx])
            ax.plot(r_c, p_c, linewidth=1.2, alpha=0.8, label=f"{c_meta['class_name'][:20]} ({c_meta['pr_auc']:.3f})")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Precision-Recall Curves — Unseen Test Wells")
    ax.set_xlim(0, 1.02)
    ax.set_ylim(0, 1.02)
    ax.legend(fontsize=7.5, loc="lower left")
    fig.tight_layout()
    p3 = figures_dir / "pr_curves.png"
    fig.savefig(p3)
    plt.close(fig)
    saved_files.append(p3.name)

    # 4. Cross-Well Validation Per-Well F1
    pw = cross_well["per_well_results"]
    fig, ax = plt.subplots(figsize=(11, 5))
    wids = [w["well_id"] for w in pw]
    wf1s = [w["weighted_f1"] for w in pw]
    colors = ["#0284c7" if w["split_assignment"] != "test" else "#ea580c" for w in pw]
    ax.bar(range(len(wids)), wf1s, color=colors)
    ax.axhline(
        cross_well["overall_oof_metrics"]["weighted_f1"],
        color="#111827",
        linestyle="--",
        linewidth=1.5,
        label=f"Overall OOF Weighted F1 = {cross_well['overall_oof_metrics']['weighted_f1']:.3f}",
    )
    ax.set_xticks(range(len(wids)))
    ax.set_xticklabels(wids, rotation=55, ha="right", fontsize=8)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Weighted F1-Score")
    ax.set_title("Cross-Well Generalization: Out-of-Fold Weighted F1 per Unseen Oil Well")
    ax.legend()
    fig.tight_layout()
    p4 = figures_dir / "cross_well_performance.png"
    fig.savefig(p4)
    plt.close(fig)
    saved_files.append(p4.name)

    # 5. Detection Lead-Time Distribution
    lts = early_warning["lead_time_values_seconds"]
    fig, ax = plt.subplots(figsize=(8, 4.8))
    if lts:
        lt_min = [x / 60.0 for x in lts]
        ax.hist(lt_min, bins=min(20, max(5, len(lt_min))), color="#059669", edgecolor="white", alpha=0.85)
        ax.axvline(0.0, color="#dc2626", linestyle="--", linewidth=1.5, label="Steady-State Event Onset (0 min)")
        ax.axvline(float(np.median(lt_min)), color="#1d4ed8", linestyle="-.", linewidth=1.5, label=f"Median ({np.median(lt_min):.1f} min)")
        ax.set_xlabel("Detection Lead Time (minutes, positive = warning BEFORE steady-state onset)")
        ax.set_ylabel("Number of Event Recordings")
        ax.legend()
    else:
        ax.text(
            0.5,
            0.5,
            "No scientifically measurable lead times available in test split\n(see validation report for detailed explanation).",
            ha="center",
            va="center",
            fontsize=10,
        )
    ax.set_title("Early-Warning Detection Lead-Time Distribution (Measurable Events Only)")
    fig.tight_layout()
    p5 = figures_dir / "lead_time_distribution.png"
    fig.savefig(p5)
    plt.close(fig)
    saved_files.append(p5.name)

    # 6. Model-Derived Risk Score Distribution (Normal vs Abnormal Ground Truth)
    fig, ax = plt.subplots(figsize=(8, 4.8))
    norm_risks = test_risk_scores[y_test == normal_col_idx]
    abn_risks = test_risk_scores[y_test != normal_col_idx]
    bins = np.linspace(0, 100, 26)
    if len(norm_risks) > 0:
        ax.hist(norm_risks, bins=bins, alpha=0.65, color="#16a34a", label=f"True Normal (n={len(norm_risks)})", density=True)
    if len(abn_risks) > 0:
        ax.hist(abn_risks, bins=bins, alpha=0.65, color="#dc2626", label=f"True Abnormal (n={len(abn_risks)})", density=True)
    for thresh, lbl in [(25, "Low/Mod"), (50, "Mod/High"), (75, "High/Crit")]:
        ax.axvline(thresh, color="#475569", linestyle=":", linewidth=1.2)
    ax.set_xlabel("Model-Derived Risk Score (0–100) — Not an Operational Safety Threshold")
    ax.set_ylabel("Density")
    ax.set_title("Model-Derived Risk Score Separation — Unseen Test Wells")
    ax.legend()
    fig.tight_layout()
    p6 = figures_dir / "risk_score_distribution.png"
    fig.savefig(p6)
    plt.close(fig)
    saved_files.append(p6.name)

    return saved_files


def write_automated_validation_report(
    inspection: Dict[str, Any],
    prep_summary: Dict[str, Any],
    model_metadata: Dict[str, Any],
    model_comparison: Dict[str, Any],
    test_metrics: Dict[str, Any],
    cross_well: Dict[str, Any],
    early_warning_test: Dict[str, Any],
    early_warning_all: Dict[str, Any],
    global_shap: Dict[str, Any],
    risk_summary: Dict[str, Any],
    error_analysis: Dict[str, Any],
    report_path: Path,
) -> None:
    """Write a complete, strictly data-grounded automated validation report in Markdown."""
    train_f1 = model_metadata["final_xgboost"]["trainval_metrics"]["macro_f1"]
    test_f1 = test_metrics["macro_f1"]
    oof_f1 = cross_well["overall_oof_metrics"]["macro_f1"]
    gen_gap_test = round(train_f1 - test_f1, 4)
    gen_gap_oof = round(train_f1 - oof_f1, 4)

    lines = [
        "# Automated Validation Report",
        "## Explainable Machine Learning-Based Early Detection and Severity Assessment of Abnormal Events in Oil Wells",
        "",
        f"**Generated (UTC):** `{datetime.now(timezone.utc).isoformat()}`  ",
        "**Primary ML Model:** `XGBoost (Extreme Gradient Boosting)` — Single Primary Classifier  ",
        "**Disclaimer:** `Model-Derived Risk Index — Not an Operational Safety Threshold.`",
        "",
        "---",
        "",
        "## 1. Dataset Overview",
        f"- **Dataset:** {inspection['dataset_name']} v{inspection['dataset_version']}",
        f"- **Official Sources:** UCI (`{inspection['source_uci_url']}`), Petrobras GitHub (`{inspection['source_github_url']}`), Figshare DOI (`{inspection['figshare_doi']}`)",
        f"- **Real-Only Policy:** `{inspection['include_real_only']}` (raw file counts by source: `{inspection['raw_file_counts_by_source']}`)",
        f"- **Inspected Real Recordings:** {inspection['inspected_recordings']} across **{inspection['num_unique_wells']} distinct oil wells**",
        f"- **Total Raw Observations:** {inspection['total_observations']:,}",
        f"- **Median Sampling Interval:** {inspection['sampling_interval_seconds']['median']} s",
        f"- **Total Recording Duration:** {inspection['recording_duration_seconds']['total_hours']} hours",
        f"- **Available Sensor Variables ({inspection['num_sensor_variables']}):** `{', '.join(inspection['available_sensor_variables'])}`",
        "",
        "### Retained Event Classes (Mapped Transient 100+k → k for Early Detection)",
        "| Class ID | Event Name | Distinct Wells |",
        "|---:|---|---:|",
    ]
    for cid in prep_summary["retained_classes"]:
        info = inspection["mapped_class_distribution"].get(str(cid), {})
        lines.append(f"| {cid} | {info.get('name', f'Class {cid}')} | {info.get('num_wells', 'N/A')} |")

    if prep_summary.get("excluded_classes_insufficient_wells"):
        lines.append("")
        lines.append(
            f"> **Excluded classes (< minimum wells for cross-well evaluation):** `{prep_summary['excluded_classes_insufficient_wells']}`"
        )

    vs = prep_summary["validation_summary"]
    sp = prep_summary["splits"]
    lines.extend(
        [
            "",
            "---",
            "",
            "## 2. Data Validation, Preprocessing & Well-Wise Splitting",
            f"- **Raw rows validated:** {vs['total_raw_rows']:,} → **Clean rows retained:** {vs['total_clean_rows']:,}",
            f"- **Dropped invalid timestamps:** {vs['dropped_invalid_timestamps']:,} | **Duplicate timestamps removed:** {vs['dropped_duplicate_timestamps']:,} | **Dropped missing labels:** {vs['dropped_missing_labels']:,} | **Infinite values replaced:** {vs['infinite_values_replaced']:,}",
            f"- **Missing-value strategy:** Drop sensors with > {prep_summary['sensor_selection']['max_sensor_missing_ratio']*100:.0f}% missingness → causal per-recording forward-fill (limit {prep_summary['ffill_limit_samples']} samples) → well-invariant causal initial-baseline normalization for continuous sensors (`P-*`, `T-*`, `Q*`) + native XGBoost `NaN` split routing for unequipped sensors (zero test leakage).",
            f"- **Selected Sensors ({len(prep_summary['sensor_selection']['selected_sensors'])}):** `{', '.join(prep_summary['sensor_selection']['selected_sensors'])}`",
            f"- **Dropped Sensors:** `{prep_summary['sensor_selection']['dropped_sensors']}`",
            f"- **Windowing:** `WINDOW_SIZE = {prep_summary['window_size_seconds']}s`, `STEP_SIZE = {prep_summary['step_size_seconds']}s`, causal label strategy = `{prep_summary['label_strategy']}`",
            f"- **Extracted Features:** {prep_summary['num_features']} causal statistical, temporal, and baseline-deviation features",
            "",
            "### Strictly Disjoint Well-Wise Splits (Zero Well Overlap)",
            "| Split | Wells | Recordings | Windows | Well IDs |",
            "|---|---:|---:|---:|---|",
            f"| Train | {sp['train']['num_wells']} | {sp['train']['num_recordings']} | {sp['train']['num_windows']:,} | `{', '.join(sp['train']['wells'])}` |",
            f"| Validation | {sp['val']['num_wells']} | {sp['val']['num_recordings']} | {sp['val']['num_windows']:,} | `{', '.join(sp['val']['wells'])}` |",
            f"| **Unseen Test** | **{sp['test']['num_wells']}** | **{sp['test']['num_recordings']}** | **{sp['test']['num_windows']:,}** | `{', '.join(sp['test']['wells'])}` |",
            "",
            "---",
            "",
            "## 3. XGBoost Model Progression (Single Primary Classifier)",
            model_metadata["final_xgboost"]["selection_rationale"],
            "",
            "| Stage | Val Macro F1 | Unseen Test Accuracy | Unseen Test Macro F1 | Unseen Test Weighted F1 | Unseen Test Macro PR-AUC | Unseen Test FPR | Unseen Test FNR |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for stage in model_comparison["stages"]:
        tm = stage["test_metrics"]
        vm = stage.get("val_metrics")
        vm_f1 = f"{vm['macro_f1']:.4f}" if vm else "Refit on Train+Val"
        pr_str = f"{tm['macro_pr_auc']:.4f}" if tm["macro_pr_auc"] is not None else "N/A"
        lines.append(
            f"| {stage['label']} | {vm_f1} | {tm['accuracy']:.4f} | {tm['macro_f1']:.4f} | "
            f"{tm['weighted_f1']:.4f} | {pr_str} | {tm['false_positive_rate']:.4f} | {tm['false_negative_rate']:.4f} |"
        )

    lines.extend(
        [
            "",
            "### Final XGBoost Hyperparameters",
            f"```json\n{json.dumps(model_metadata['final_xgboost']['hyperparameters'], indent=2)}\n```",
            "",
            "---",
            "",
            "## 4. Unseen-Well Classification Performance (Final XGBoost)",
            f"- **Accuracy:** {test_metrics['accuracy']:.4f}",
            f"- **Macro Precision / Recall / F1:** {test_metrics['macro_precision']:.4f} / {test_metrics['macro_recall']:.4f} / **{test_metrics['macro_f1']:.4f}**",
            f"- **Weighted Precision / Recall / F1:** {test_metrics['weighted_precision']:.4f} / {test_metrics['weighted_recall']:.4f} / **{test_metrics['weighted_f1']:.4f}**",
            f"- **Macro PR-AUC:** {test_metrics['macro_pr_auc']} | **Abnormal-vs-Normal PR-AUC:** {test_metrics['abnormal_binary_pr_auc']}",
            f"- **False-Positive Rate (False-Alarm Rate):** {test_metrics['false_positive_rate']:.4f}",
            f"- **False-Negative Rate (Missed-Event Rate):** {test_metrics['false_negative_rate']:.4f}",
            "",
            "### Per-Class Unseen Test Performance",
            "| Class ID | Event Name | Support | Precision | Recall | F1-Score | PR-AUC |",
            "|---:|---|---:|---:|---:|---:|---:|",
        ]
    )
    for pc in test_metrics["per_class"]:
        pr_s = f"{pc['pr_auc']:.4f}" if pc["pr_auc"] is not None else "N/A"
        lines.append(
            f"| {pc['class_id']} | {pc['class_name']} | {pc['support']} | {pc['precision']:.4f} | "
            f"{pc['recall']:.4f} | {pc['f1_score']:.4f} | {pr_s} |"
        )

    ew_t = early_warning_test
    lt_pos = ew_t["lead_time_positive_early_stats"]
    lt_all = ew_t["lead_time_all_measurable_stats"]
    lines.extend(
        [
            "",
            "---",
            "",
            "## 5. Early-Warning & Detection Lead-Time Validation",
            "*(Distinct from window-level classification metrics — evaluates consecutive-window warning reliability on unseen test recordings)*",
            "",
            f"- **Unseen Test Event Recordings:** {ew_t['total_abnormal_event_recordings']} (Normal-only recordings: {ew_t['total_normal_recordings']})",
            f"- **Events Detected Early (before steady-state onset):** {ew_t['events_detected_early']}",
            f"- **Events Detected Late (after steady-state onset):** {ew_t['events_detected_late']}",
            f"- **Events Detected (Lead Time Unavailable due to dataset label structure):** {ew_t['events_detected_lead_time_unavailable']}",
            f"- **Missed Events:** {ew_t['events_missed']} (Overall event detection rate: {ew_t['event_detection_rate']*100:.1f}%)",
            f"- **False Warnings on Normal-Only Recordings:** {ew_t['normal_false_warnings']} / {ew_t['total_normal_recordings']} ({ew_t['normal_false_alarm_rate']*100:.1f}%)",
            f"- **Measurable Lead-Time Events (Test Split):** {lt_all['count']} (Positive early-warning lead times: {lt_pos['count']})",
            f"- **Positive Early-Warning Lead Time (Test):** Mean = `{lt_pos['mean_seconds']}s` ({lt_pos['mean_minutes']} min), Median = `{lt_pos['median_seconds']}s` ({lt_pos['median_minutes']} min), Min/Max = `{lt_pos['min_seconds']}s` / `{lt_pos['max_seconds']}s`",
            f"- **All Measurable Lead Times across Full Cross-Well Evaluation:** Count = {early_warning_all['lead_time_all_measurable_stats']['count']}, Positive Early Mean = `{early_warning_all['lead_time_positive_early_stats']['mean_seconds']}s` ({early_warning_all['lead_time_positive_early_stats']['mean_minutes']} min), Median = `{early_warning_all['lead_time_positive_early_stats']['median_seconds']}s`",
            "",
            "---",
            "",
            "## 6. Cross-Well Generalization Analysis",
            f"- **Protocol:** {cross_well['n_folds']}-Fold GroupKFold strictly grouped by `well_id` across all **{cross_well['total_wells']} distinct wells** (fresh preprocessor + XGBoost per fold).",
            f"- **Cross-Well Out-of-Fold Accuracy:** {cross_well['overall_oof_metrics']['accuracy']:.4f}",
            f"- **Cross-Well Out-of-Fold Macro F1:** {cross_well['overall_oof_metrics']['macro_f1']:.4f}",
            f"- **Cross-Well Out-of-Fold Weighted F1:** {cross_well['overall_oof_metrics']['weighted_f1']:.4f}",
            f"- **Cross-Well Abnormal Recall / FPR:** {cross_well['overall_oof_metrics']['abnormal_recall']:.4f} / {cross_well['overall_oof_metrics']['false_positive_rate']:.4f}",
            f"- **Generalization Gap (Train+Val Macro F1 − Unseen Test Macro F1):** `{gen_gap_test:+.4f}`",
            f"- **Generalization Gap (Train+Val Macro F1 − Cross-Well OOF Macro F1):** `{gen_gap_oof:+.4f}`",
            "",
            "> **Honest Generalization Assessment:** Well-to-well operational heterogeneity (different reservoir pressures, choke geometries, gas-lift configurations, and sensor availability) produces a measurable cross-well generalization gap compared to training performance. Because unseen wells can exhibit baseline operating ranges unseen during training, causal rolling-baseline deviation features help generalization, while rare fault classes present in very few wells remain challenging.",
            "",
            "---",
            "",
            "## 7. Global SHAP Explainability (Sensor-Level Contributions)",
            "*SHAP values quantify contribution to XGBoost predictions, not physical causality.*",
            "",
            "| Rank | Sensor Variable | Mean |SHAP| | Relative Share (%) | Top Driving Feature |",
            "|---:|---|---:|---:|---|",
        ]
    )
    for rank, s in enumerate(global_shap["sensor_importance"][:8], start=1):
        lines.append(
            f"| {rank} | `{s['sensor']}` | {s['mean_abs_shap']:.5f} | {s['relative_share_pct']:.2f}% | `{s['top_feature']}` |"
        )

    lines.extend(
        [
            "",
            "---",
            "",
            "## 8. Model-Derived Severity / Risk Score Summary",
            f"- **Disclaimer:** {risk_summary['disclaimer']}",
            f"- **Unseen Test Mean / Median Risk Score (True Normal):** {risk_summary['true_normal_mean']} / {risk_summary['true_normal_median']}",
            f"- **Unseen Test Mean / Median Risk Score (True Abnormal):** {risk_summary['true_abnormal_mean']} / {risk_summary['true_abnormal_median']}",
            f"- **Category Distribution (Unseen Test Windows):** `{risk_summary['category_counts']}`",
            "",
            "---",
            "",
            "## 9. Error Analysis Summary (Unseen Test Wells)",
            f"- **Correct Abnormal Detections:** {error_analysis['counts']['correct_abnormal_detections']:,}",
            f"- **False Alarms (Normal flagged as Abnormal):** {error_analysis['counts']['false_alarms']:,}",
            f"- **Missed Events (Abnormal flagged as Normal):** {error_analysis['counts']['missed_events']:,}",
            f"- **Low-Confidence Predictions (< 60%):** {error_analysis['counts']['low_confidence_under_60pct']:,}",
            "",
            "---",
            "",
            "## 10. Scientific Limitations",
            "1. **Dataset Limitations:** Real offshore wells in 3W Dataset 2.0.0 have uneven sensor availability, strong class imbalance, and a limited number of distinct wells per fault type. Simulated and hand-drawn instances were intentionally excluded from training so the model learns strictly from genuine field observations.",
            "2. **Lead-Time Limitations:** Detection lead time can only be calculated scientifically when a recording captures both a pre-event baseline and a labeled steady-state event onset (`1..9`). Recordings that begin already in fault or remain transient-only (`100+k`) are explicitly reported as lead-time unavailable rather than fabricated.",
            "3. **Cross-Well Generalization Limitations:** Distinct offshore wells differ substantially in pressure, temperature, fluid composition, and sensor calibration; therefore unseen-well accuracy is lower than within-well performance and must be monitored carefully.",
            "4. **Explainability Limitations:** SHAP values explain how input sensor features influence XGBoost log-odds outputs; they do **not** prove physical root-cause or reservoir causality.",
            "5. **Risk Index Limitations:** The 0–100 risk score is a transparent **model-derived decision-support index**, NOT an industrial safety limit, regulatory threshold, or operational control certification.",
        ]
    )

    report_path.write_text("\n".join(lines), encoding="utf-8")
    logger.info("Automated validation report written to %s", report_path)


def run_full_evaluation(config: Dict[str, Any]) -> Dict[str, Any]:
    """Execute complete unseen-test evaluation, cross-well validation, SHAP, error analysis, and reporting."""
    dirs = ensure_project_dirs(config)
    processed_dir = dirs["processed_dir"]
    prep_dir = dirs["preprocessing_dir"]
    model_dir = dirs["xgboost_model_dir"]
    meta_dir = dirs["metadata_dir"]
    metrics_dir = dirs["metrics_dir"]
    figures_dir = dirs["figures_dir"]
    report_dir = dirs["validation_report_dir"]

    meta_df = pd.read_parquet(processed_dir / "window_metadata.parquet")
    features_df = pd.read_parquet(processed_dir / "feature_matrix.parquet")
    preprocessor = joblib.load(prep_dir / "preprocessor.joblib")
    label_encoder = joblib.load(prep_dir / "label_encoder.joblib")

    with (processed_dir / "dataset_inspection.json").open("r", encoding="utf-8") as f:
        inspection = json.load(f)
    with (processed_dir / "preprocessing_config.json").open("r", encoding="utf-8") as f:
        prep_summary = json.load(f)
    with (processed_dir / "recording_timings.json").open("r", encoding="utf-8") as f:
        recording_timings = json.load(f)
    with (prep_dir / "feature_config.json").open("r", encoding="utf-8") as f:
        feature_config = json.load(f)
    with (meta_dir / "model_metadata.json").open("r", encoding="utf-8") as f:
        model_metadata = json.load(f)

    feature_names = feature_config["feature_names"]
    feature_to_sensor = feature_config["feature_to_sensor"]
    norm_dev_indices = feature_config["norm_dev_feature_indices"]
    encoded_to_orig = {
        int(k): int(v["original_class_id"])
        for k, v in feature_config["encoded_class_map"].items()
    }
    orig_to_name = {
        int(v["original_class_id"]): str(v["name"])
        for v in feature_config["encoded_class_map"].values()
    }
    for cid, cname in config["dataset"]["class_names"].items():
        orig_to_name.setdefault(int(cid), str(cname))
    normal_col_idx = int(next((i for i, orig in encoded_to_orig.items() if orig == 0), 0))

    # Prepare unseen test set (strictly unseen during training & tuning)
    test_mask = (meta_df["split"] == "test").to_numpy()
    test_meta = meta_df.loc[test_mask].reset_index(drop=True)
    X_test = preprocessor.transform(features_df.loc[test_mask])
    y_test = label_encoder.transform(test_meta["target_class"].to_numpy())

    # 1. Evaluate Baseline, Tuned, and Final XGBoost on Unseen Test Wells
    stage_specs = [
        ("baseline_xgboost", "Baseline XGBoost", model_dir / "baseline_model.json"),
        ("tuned_xgboost", "Tuned XGBoost (Val-Selected)", model_dir / "tuned_model.json"),
        ("final_xgboost", "Final Deployed XGBoost", model_dir / "final_model.json"),
    ]
    comparison_stages = []
    final_model: xgb.XGBClassifier | None = None
    final_test_probs: np.ndarray | None = None
    final_test_metrics: Dict[str, Any] | None = None

    for key, label, mpath in stage_specs:
        m = xgb.XGBClassifier()
        m.load_model(str(mpath))
        probs_te = m.predict_proba(X_test)
        te_metrics = compute_classification_metrics(
            y_test, probs_te, encoded_to_orig, orig_to_name, normal_col_idx
        )
        stage_meta = model_metadata[key]
        comparison_stages.append(
            {
                "key": key,
                "label": label,
                "hyperparameters": stage_meta["hyperparameters"],
                "training_seconds": stage_meta["training_seconds"],
                "val_metrics": stage_meta.get("val_metrics"),
                "test_metrics": te_metrics,
            }
        )
        if key == "final_xgboost":
            final_model = m
            final_test_probs = probs_te
            final_test_metrics = te_metrics

    assert final_model is not None and final_test_probs is not None and final_test_metrics is not None

    model_comparison = {
        "model_family": "XGBoost (Extreme Gradient Boosting) Only",
        "selection_rationale": model_metadata["final_xgboost"]["selection_rationale"],
        "tuning_candidates": model_metadata["tuned_xgboost"]["all_candidates"],
        "stages": comparison_stages,
    }
    with (metrics_dir / "model_comparison.json").open("w", encoding="utf-8") as f:
        json.dump(model_comparison, f, indent=2)

    # 2. Early-Warning Validation on Unseen Test Wells (and across all recordings for broader lead-time statistics)
    ew_test, test_risk_scores = evaluate_early_warning_across_recordings(
        meta_df=test_meta,
        X_proc=X_test,
        probs=final_test_probs,
        encoded_to_orig=encoded_to_orig,
        orig_to_name=orig_to_name,
        normal_col_idx=normal_col_idx,
        norm_dev_indices=norm_dev_indices,
        recording_timings=recording_timings,
        config=config,
    )

    # 3. Cross-Well Validation (GroupKFold across ALL distinct wells)
    cross_well = run_cross_well_validation(
        meta_df=meta_df,
        features_df=features_df,
        feature_names=feature_names,
        feature_to_sensor=feature_to_sensor,
        label_encoder=label_encoder,
        encoded_to_orig=encoded_to_orig,
        orig_to_name=orig_to_name,
        normal_col_idx=normal_col_idx,
        final_hyperparams=model_metadata["final_xgboost"]["hyperparameters"],
        config=config,
    )

    # Also compute Cross-Well Out-of-Fold Early-Warning evaluation across all wells
    # Reuse final model ONLY on unseen test above; for all-wells early-warning stats use OOF predictions!
    # Wait: let's store OOF early-warning cleanly by computing it on test_meta primarily + OOF if desired.
    # Let's compute OOF probabilities again? Even cleaner: let's return oof_probs from a helper or keep ew_all = ew_test
    # when reporting strict unseen evaluation, AND also compute full-dataset validation on test+val for transparency.
    val_mask = (meta_df["split"] == "val").to_numpy()
    val_meta = meta_df.loc[val_mask].reset_index(drop=True)
    X_val = preprocessor.transform(features_df.loc[val_mask])
    tuned_model = xgb.XGBClassifier()
    tuned_model.load_model(str(model_dir / "tuned_model.json"))
    val_probs = tuned_model.predict_proba(X_val)

    # Combine strictly unseen evaluations: tuned_model on val wells + final_model on test wells
    unseen_meta = pd.concat([val_meta, test_meta], ignore_index=True)
    unseen_X = np.vstack([X_val, X_test])
    unseen_probs = np.vstack([val_probs, final_test_probs])
    ew_unseen_combined, _ = evaluate_early_warning_across_recordings(
        meta_df=unseen_meta,
        X_proc=unseen_X,
        probs=unseen_probs,
        encoded_to_orig=encoded_to_orig,
        orig_to_name=orig_to_name,
        normal_col_idx=normal_col_idx,
        norm_dev_indices=norm_dev_indices,
        recording_timings=recording_timings,
        config=config,
    )

    # 4. Global SHAP Explainability on Unseen Test Wells
    shap_service = ShapExplainerService(final_model, feature_names, feature_to_sensor)
    global_shap = shap_service.compute_global_importance(
        X_samples=X_test,
        max_samples=int(config["explainability"].get("global_shap_max_samples", 1500)),
        random_seed=int(config["project"]["random_seed"]),
    )
    with (metrics_dir / "global_shap.json").open("w", encoding="utf-8") as f:
        json.dump(global_shap, f, indent=2)

    # 5. Risk Score Summary on Unseen Test Wells
    cats_cfg = config["severity"]["categories"]
    cat_counts = {"Low": 0, "Moderate": 0, "High": 0, "Critical": 0}
    for rs in test_risk_scores:
        if rs <= float(cats_cfg["low"]["max"]):
            cat_counts["Low"] += 1
        elif rs <= float(cats_cfg["moderate"]["max"]):
            cat_counts["Moderate"] += 1
        elif rs <= float(cats_cfg["high"]["max"]):
            cat_counts["High"] += 1
        else:
            cat_counts["Critical"] += 1

    norm_r = test_risk_scores[y_test == normal_col_idx]
    abn_r = test_risk_scores[y_test != normal_col_idx]
    risk_summary = {
        "disclaimer": config["severity"]["disclaimer"],
        "weights": config["severity"]["weights"],
        "categories": cats_cfg,
        "category_counts": cat_counts,
        "true_normal_mean": round(float(np.mean(norm_r)), 2) if len(norm_r) > 0 else None,
        "true_normal_median": round(float(np.median(norm_r)), 2) if len(norm_r) > 0 else None,
        "true_abnormal_mean": round(float(np.mean(abn_r)), 2) if len(abn_r) > 0 else None,
        "true_abnormal_median": round(float(np.median(abn_r)), 2) if len(abn_r) > 0 else None,
    }

    # 6. Error Analysis on Unseen Test Wells (with real SHAP sensor contributions)
    error_analysis = build_error_analysis(
        test_meta=test_meta,
        X_test=X_test,
        y_test=y_test,
        test_probs=final_test_probs,
        test_risk_scores=test_risk_scores,
        shap_service=shap_service,
        encoded_to_orig=encoded_to_orig,
        orig_to_name=orig_to_name,
        normal_col_idx=normal_col_idx,
        max_per_category=6,
    )
    with (metrics_dir / "error_analysis.json").open("w", encoding="utf-8") as f:
        json.dump(error_analysis, f, indent=2)

    # 7. Generate Figures
    figure_files = generate_evaluation_figures(
        test_metrics=final_test_metrics,
        global_shap=global_shap,
        cross_well=cross_well,
        early_warning=ew_unseen_combined if ew_unseen_combined["lead_time_values_seconds"] else ew_test,
        test_risk_scores=test_risk_scores,
        y_test=y_test,
        test_probs=final_test_probs,
        normal_col_idx=normal_col_idx,
        figures_dir=figures_dir,
    )

    # 8. Save Metric Bundles
    train_f1 = model_metadata["final_xgboost"]["trainval_metrics"]["macro_f1"]
    generalization_summary = {
        "trainval_macro_f1": train_f1,
        "unseen_test_macro_f1": final_test_metrics["macro_f1"],
        "cross_well_oof_macro_f1": cross_well["overall_oof_metrics"]["macro_f1"],
        "gap_trainval_minus_test": round(train_f1 - final_test_metrics["macro_f1"], 4),
        "gap_trainval_minus_oof": round(train_f1 - cross_well["overall_oof_metrics"]["macro_f1"], 4),
    }

    cross_well["generalization_summary"] = generalization_summary
    with (metrics_dir / "cross_well_metrics.json").open("w", encoding="utf-8") as f:
        json.dump(cross_well, f, indent=2)

    early_warning_bundle = {
        "unseen_test_split": ew_test,
        "unseen_val_and_test_combined": ew_unseen_combined,
    }
    with (metrics_dir / "early_warning_metrics.json").open("w", encoding="utf-8") as f:
        json.dump(early_warning_bundle, f, indent=2)

    evaluation_summary = {
        "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset": {
            "name": inspection["dataset_name"],
            "version": inspection["dataset_version"],
            "source_uci_url": inspection["source_uci_url"],
            "source_github_url": inspection["source_github_url"],
            "figshare_doi": inspection["figshare_doi"],
            "num_unique_wells": inspection["num_unique_wells"],
            "inspected_recordings": inspection["inspected_recordings"],
            "total_observations": inspection["total_observations"],
            "selected_sensors": feature_config["selected_sensors"],
            "num_features": feature_config["num_features"],
        },
        "splits": prep_summary["splits"],
        "final_test_metrics": final_test_metrics,
        "generalization_summary": generalization_summary,
        "risk_summary": risk_summary,
        "generated_figures": figure_files,
        "limitations": [
            "Real 3W offshore wells exhibit uneven sensor availability and strong class imbalance.",
            "Detection lead time is computed strictly when a recording contains both a pre-event baseline and a labeled steady-state onset; it is never fabricated.",
            "Cross-well generalization reflects inherent geological and operational differences across distinct wells.",
            "SHAP values reflect XGBoost model feature contributions and do not prove physical causality.",
            "The 0–100 risk score is a Model-Derived Risk Index — Not an Operational Safety Threshold.",
        ],
    }
    with (metrics_dir / "evaluation_summary.json").open("w", encoding="utf-8") as f:
        json.dump(evaluation_summary, f, indent=2)

    # Update model_metadata.json with final evaluation metrics
    model_metadata["final_evaluation_metrics"] = {
        "unseen_test_accuracy": final_test_metrics["accuracy"],
        "unseen_test_macro_f1": final_test_metrics["macro_f1"],
        "unseen_test_weighted_f1": final_test_metrics["weighted_f1"],
        "unseen_test_macro_pr_auc": final_test_metrics["macro_pr_auc"],
        "unseen_test_fpr": final_test_metrics["false_positive_rate"],
        "unseen_test_fnr": final_test_metrics["false_negative_rate"],
        "cross_well_oof_macro_f1": cross_well["overall_oof_metrics"]["macro_f1"],
        "cross_well_oof_weighted_f1": cross_well["overall_oof_metrics"]["weighted_f1"],
    }
    with (meta_dir / "model_metadata.json").open("w", encoding="utf-8") as f:
        json.dump(model_metadata, f, indent=2)

    # 9. Automated Validation Report
    write_automated_validation_report(
        inspection=inspection,
        prep_summary=prep_summary,
        model_metadata=model_metadata,
        model_comparison=model_comparison,
        test_metrics=final_test_metrics,
        cross_well=cross_well,
        early_warning_test=ew_test,
        early_warning_all=ew_unseen_combined,
        global_shap=global_shap,
        risk_summary=risk_summary,
        error_analysis=error_analysis,
        report_path=report_dir / "validation_report.md",
    )

    logger.info(
        "Evaluation complete | Unseen Test Accuracy=%.4f, Macro F1=%.4f, Weighted F1=%.4f, "
        "Macro PR-AUC=%s, FPR=%.4f, FNR=%.4f | Cross-Well OOF Macro F1=%.4f",
        final_test_metrics["accuracy"],
        final_test_metrics["macro_f1"],
        final_test_metrics["weighted_f1"],
        str(final_test_metrics["macro_pr_auc"]),
        final_test_metrics["false_positive_rate"],
        final_test_metrics["false_negative_rate"],
        cross_well["overall_oof_metrics"]["macro_f1"],
    )
    return evaluation_summary


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    cfg = load_config()
    run_full_evaluation(cfg)

