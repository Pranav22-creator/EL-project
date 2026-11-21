"""
XGBoost-only supervised multiclass training pipeline.

IMPORTANT ARCHITECTURE CONSTRAINT:
  Uses ONLY ONE PRIMARY ML CLASSIFICATION MODEL: XGBoost (Extreme Gradient Boosting).
  Does NOT implement competing algorithms (Random Forest, SVM, LSTM, Autoencoder, etc.).

Trains and compares three progressive XGBoost configurations:
  1. Baseline XGBoost: default starter hyperparameters on training wells
  2. Tuned XGBoost: best hyperparameter configuration selected strictly on validation wells
  3. Final XGBoost: deployed XGBoost model trained with selected configuration and optimal
     boosting rounds (keeping unseen test wells 100% untouched until final evaluation)
"""

from __future__ import annotations

import json
import logging
import time
from datetime import datetime, timezone
from typing import Any, Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import accuracy_score, f1_score, log_loss, precision_score, recall_score
from sklearn.utils.class_weight import compute_sample_weight

from ml.config_loader import ensure_project_dirs, load_config

logger = logging.getLogger("train_xgboost")


def _compute_tempered_sample_weights(
    y: np.ndarray,
    power: float = 0.90,
    max_ratio: float = 40.0,
) -> np.ndarray:
    """
    Compute balanced class weights (near-full inverse frequency, capped at max_ratio)
    so severe minority-event classes (e.g., 400 vs 106,000 windows) overcome prior
    log-odds collapse without single-sample instability.
    """
    raw_weights = compute_sample_weight(class_weight="balanced", y=y)
    tempered = np.power(raw_weights, power)
    min_w = float(np.min(tempered))
    if min_w > 0:
        tempered = np.minimum(tempered, min_w * max_ratio)
    return (tempered / np.mean(tempered)).astype(np.float32)


def _evaluate_quick(y_true: np.ndarray, probs: np.ndarray, num_classes: int) -> Dict[str, float]:
    preds = np.argmax(probs, axis=1)
    all_labels = list(range(num_classes))
    present_labels = sorted(np.unique(y_true).tolist())
    return {
        "accuracy": round(float(accuracy_score(y_true, preds)), 4),
        "macro_precision": round(
            float(precision_score(y_true, preds, labels=present_labels, average="macro", zero_division=0)), 4
        ),
        "macro_recall": round(
            float(recall_score(y_true, preds, labels=present_labels, average="macro", zero_division=0)), 4
        ),
        "macro_f1": round(
            float(f1_score(y_true, preds, labels=present_labels, average="macro", zero_division=0)), 4
        ),
        "weighted_f1": round(
            float(f1_score(y_true, preds, labels=present_labels, average="weighted", zero_division=0)), 4
        ),
        "log_loss": round(float(log_loss(y_true, probs, labels=all_labels)), 4),
    }


def _build_xgb_classifier(
    params: Dict[str, Any],
    num_classes: int,
    random_seed: int,
    early_stopping_rounds: int | None = None,
) -> xgb.XGBClassifier:
    kwargs: Dict[str, Any] = {
        "objective": "multi:softprob",
        "num_class": num_classes,
        "eval_metric": "mlogloss",
        "tree_method": "hist",
        "n_jobs": -1,
        "random_state": random_seed,
        "n_estimators": int(params["n_estimators"]),
        "max_depth": int(params["max_depth"]),
        "learning_rate": float(params["learning_rate"]),
        "subsample": float(params["subsample"]),
        "colsample_bytree": float(params["colsample_bytree"]),
        "min_child_weight": float(params["min_child_weight"]),
        "reg_alpha": float(params["reg_alpha"]),
        "reg_lambda": float(params["reg_lambda"]),
    }
    if early_stopping_rounds is not None and early_stopping_rounds > 0:
        kwargs["early_stopping_rounds"] = int(early_stopping_rounds)
    return xgb.XGBClassifier(**kwargs)


def train_xgboost_models(config: Dict[str, Any]) -> Dict[str, Any]:
    """
    Train Baseline, Tuned, and Final XGBoost models strictly respecting well-wise splits.
    Unseen test wells are NEVER touched during training or hyperparameter selection.
    """
    dirs = ensure_project_dirs(config)
    processed_dir = dirs["processed_dir"]
    prep_dir = dirs["preprocessing_dir"]
    model_dir = dirs["xgboost_model_dir"]
    meta_dir = dirs["metadata_dir"]

    meta_df = pd.read_parquet(processed_dir / "window_metadata.parquet")
    features_df = pd.read_parquet(processed_dir / "feature_matrix.parquet")
    preprocessor = joblib.load(prep_dir / "preprocessor.joblib")
    label_encoder = joblib.load(prep_dir / "label_encoder.joblib")
    with (prep_dir / "feature_config.json").open("r", encoding="utf-8") as f:
        feature_config = json.load(f)
    with (processed_dir / "preprocessing_config.json").open("r", encoding="utf-8") as f:
        prep_summary = json.load(f)

    seed = int(config["project"]["random_seed"])
    xgb_cfg = config["xgboost"]
    use_weights = bool(xgb_cfg.get("use_class_weights", True))
    es_rounds = int(xgb_cfg.get("early_stopping_rounds", 25))
    num_classes = len(label_encoder.classes_)

    # Split masks (strictly well-wise disjoint)
    train_mask = (meta_df["split"] == "train").to_numpy()
    val_mask = (meta_df["split"] == "val").to_numpy()

    X_train = preprocessor.transform(features_df.loc[train_mask])
    y_train = label_encoder.transform(meta_df.loc[train_mask, "target_class"].to_numpy())

    X_val = preprocessor.transform(features_df.loc[val_mask])
    y_val = label_encoder.transform(meta_df.loc[val_mask, "target_class"].to_numpy())

    w_train = _compute_tempered_sample_weights(y_train) if use_weights else None
    w_val = _compute_tempered_sample_weights(y_val) if use_weights else None

    logger.info(
        "Training XGBoost (%d classes) on %d train windows (%d wells), validating on %d val windows (%d wells).",
        num_classes,
        len(X_train),
        prep_summary["splits"]["train"]["num_wells"],
        len(X_val),
        prep_summary["splits"]["val"]["num_wells"],
    )

    # ------------------------------------------------------------------
    # 1. Baseline XGBoost
    # ------------------------------------------------------------------
    t0 = time.perf_counter()
    base_params = dict(xgb_cfg["baseline"])
    baseline_model = _build_xgb_classifier(base_params, num_classes, seed, early_stopping_rounds=None)
    baseline_model.fit(X_train, y_train, verbose=False)
    base_time = round(time.perf_counter() - t0, 2)

    base_train_metrics = _evaluate_quick(y_train, baseline_model.predict_proba(X_train), num_classes)
    base_val_metrics = _evaluate_quick(y_val, baseline_model.predict_proba(X_val), num_classes)
    baseline_model.save_model(str(model_dir / "baseline_model.json"))
    logger.info(
        "Baseline XGBoost done in %.2fs | Val Macro F1=%.4f, Val Weighted F1=%.4f, Val LogLoss=%.4f",
        base_time,
        base_val_metrics["macro_f1"],
        base_val_metrics["weighted_f1"],
        base_val_metrics["log_loss"],
    )

    # ------------------------------------------------------------------
    # 2. Legitimate Validation-Set Hyperparameter Tuning (XGBoost ONLY)
    # ------------------------------------------------------------------
    tuning_results: List[Dict[str, Any]] = []
    best_tuned_model: xgb.XGBClassifier | None = None
    best_tuned_record: Dict[str, Any] | None = None

    for cand in xgb_cfg["tuning_grid"]:
        t_c = time.perf_counter()
        cand_name = cand["name"]
        model_c = _build_xgb_classifier(cand, num_classes, seed, early_stopping_rounds=es_rounds)
        model_c.fit(
            X_train,
            y_train,
            sample_weight=w_train,
            eval_set=[(X_val, y_val)],
            sample_weight_eval_set=[w_val] if w_val is not None else None,
            verbose=False,
        )
        elapsed = round(time.perf_counter() - t_c, 2)
        best_iter = int(getattr(model_c, "best_iteration", cand["n_estimators"] - 1)) + 1
        train_m = _evaluate_quick(y_train, model_c.predict_proba(X_train), num_classes)
        val_m = _evaluate_quick(y_val, model_c.predict_proba(X_val), num_classes)

        rec = {
            "name": cand_name,
            "hyperparameters": {k: v for k, v in cand.items() if k != "name"},
            "best_iteration": best_iter,
            "training_seconds": elapsed,
            "train_metrics": train_m,
            "val_metrics": val_m,
        }
        tuning_results.append(rec)
        logger.info(
            "Tuned candidate %-26s (iter=%3d, %.2fs) | Val Macro F1=%.4f, Weighted F1=%.4f, LogLoss=%.4f",
            cand_name,
            best_iter,
            elapsed,
            val_m["macro_f1"],
            val_m["weighted_f1"],
            val_m["log_loss"],
        )

        # Select strictly by Validation Macro F1 (primary metric for imbalanced events), tie-break on lower log-loss
        if best_tuned_record is None or (
            (val_m["macro_f1"], -val_m["log_loss"])
            > (best_tuned_record["val_metrics"]["macro_f1"], -best_tuned_record["val_metrics"]["log_loss"])
        ):
            best_tuned_record = rec
            best_tuned_model = model_c

    assert best_tuned_model is not None and best_tuned_record is not None
    best_tuned_model.save_model(str(model_dir / "tuned_model.json"))

    # ------------------------------------------------------------------
    # 3. Final Deployed XGBoost
    #    Refit on Train + Validation wells with the tuned hyperparameters
    #    and exact best_iteration (keeping Test wells 100% UNSEEN!).
    #    Note: preprocessor remains fit on train+val for final model? NO —
    #    to guarantee zero drift between saved preprocessor and evaluation,
    #    we keep the saved training-fit preprocessor fixed (all imputation medians
    #    from train wells only), and train Final XGBoost on Train+Val wells.
    # ------------------------------------------------------------------
    t_f = time.perf_counter()
    trainval_mask = (meta_df["split"].isin(["train", "val"])).to_numpy()
    X_trainval = preprocessor.transform(features_df.loc[trainval_mask])
    y_trainval = label_encoder.transform(meta_df.loc[trainval_mask, "target_class"].to_numpy())
    w_trainval = _compute_tempered_sample_weights(y_trainval) if use_weights else None

    final_params = dict(best_tuned_record["hyperparameters"])
    final_params["n_estimators"] = max(100, int(best_tuned_record["best_iteration"]))
    final_model = _build_xgb_classifier(final_params, num_classes, seed, early_stopping_rounds=None)
    final_model.fit(X_trainval, y_trainval, sample_weight=w_trainval, verbose=False)
    final_time = round(time.perf_counter() - t_f, 2)
    final_trainval_metrics = _evaluate_quick(
        y_trainval, final_model.predict_proba(X_trainval), num_classes
    )
    final_model.save_model(str(model_dir / "final_model.json"))
    logger.info(
        "Final XGBoost trained on Train+Val (%d windows, %d trees) in %.2fs | Train+Val Macro F1=%.4f",
        len(X_trainval),
        final_params["n_estimators"],
        final_time,
        final_trainval_metrics["macro_f1"],
    )

    # Save reproducible training metadata & model versioning record
    metadata = {
        "model_family": "XGBoost (Extreme Gradient Boosting)",
        "ml_task": "Supervised Multiclass Abnormal-Event Classification",
        "single_primary_model_only": True,
        "xgboost_version": xgb.__version__,
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_name": config["dataset"]["name"],
        "dataset_version": config["dataset"]["version"],
        "num_classes": num_classes,
        "classes": feature_config["encoded_class_map"],
        "num_features": feature_config["num_features"],
        "num_sensors": feature_config["num_sensors"],
        "selected_sensors": feature_config["selected_sensors"],
        "class_weighting": "balanced_capped_40x_p090" if use_weights else "none",
        "splits": prep_summary["splits"],
        "baseline_xgboost": {
            "hyperparameters": base_params,
            "class_weighting": "none",
            "training_seconds": base_time,
            "train_metrics": base_train_metrics,
            "val_metrics": base_val_metrics,
            "model_path": "models/xgboost_model/baseline_model.json",
        },
        "tuned_xgboost": {
            "selected_candidate": best_tuned_record["name"],
            "hyperparameters": best_tuned_record["hyperparameters"],
            "best_iteration": best_tuned_record["best_iteration"],
            "training_seconds": best_tuned_record["training_seconds"],
            "train_metrics": best_tuned_record["train_metrics"],
            "val_metrics": best_tuned_record["val_metrics"],
            "all_candidates": tuning_results,
            "model_path": "models/xgboost_model/tuned_model.json",
        },
        "final_xgboost": {
            "hyperparameters": final_params,
            "trained_on_splits": ["train", "val"],
            "unseen_test_wells": prep_summary["splits"]["test"]["wells"],
            "training_seconds": final_time,
            "trainval_metrics": final_trainval_metrics,
            "selection_rationale": (
                f"Selected tuned XGBoost configuration '{best_tuned_record['name']}' based on highest "
                f"validation Macro F1 ({best_tuned_record['val_metrics']['macro_f1']:.4f} vs baseline "
                f"{base_val_metrics['macro_f1']:.4f}) with tempered class weighting and early stopping "
                f"at {best_tuned_record['best_iteration']} boosting rounds, then refit on Train+Val wells "
                "while keeping Test wells completely unseen."
            ),
            "model_path": "models/xgboost_model/final_model.json",
        },
    }

    with (meta_dir / "model_metadata.json").open("w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    return metadata


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    cfg = load_config()
    train_xgboost_models(cfg)

