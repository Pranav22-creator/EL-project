"""
Two-Stage Hierarchical LightGBM + XGBoost Ensemble for Oil-Well Early Detection.

Architecture:
  - Stage 1 (Binary Abnormal Detector): Trained strictly on REAL training wells
    with NaN-preserving random sensor-dropout augmentation. Blends LightGBM + XGBoost
    probabilities to produce calibrated P(Abnormal | x) = 1 - P(Normal | x).
  - Stage 2 (Abnormal Fault Classifier): Trained strictly on ABNORMAL windows
    (optionally augmented with 3W v2.0.0 SIMULATED_* and DRAWN_* fault windows at
    reduced weight) with NaN-preserving random sensor-dropout augmentation. Blends
    LightGBM + XGBoost probabilities to produce P(Fault_k | Abnormal, x).

Combined 10-class posterior:
  - P(Normal | x)  = 1 - P(Abnormal | x)
  - P(Fault_k | x) = P(Abnormal | x) * P(Fault_k | Abnormal, x)
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import lightgbm as lgb
import numpy as np
import xgboost as xgb
from sklearn.utils.class_weight import compute_sample_weight

ALGORITHM_NAME = "Two-Stage Hierarchical LightGBM + XGBoost"


def apply_nan_sensor_dropout(
    X: np.ndarray,
    y: np.ndarray,
    base_weights: np.ndarray,
    n_sensors: int = 11,
    features_per_sensor: int = 6,
    n_copies: int = 1,
    min_drop: int = 1,
    max_drop: int = 7,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Append copies of (X, y, base_weights) with randomly masked sensors set to NaN.

    Preserves NaN values rather than zero-imputing so missing sensors never impersonate
    zero-deviation healthy readings.
    """
    X_arr = np.asarray(X, dtype=np.float32)
    y_arr = np.asarray(y, dtype=np.int32)
    w_arr = np.asarray(base_weights, dtype=np.float32)

    if n_copies <= 0 or len(X_arr) == 0:
        return X_arr, y_arr, w_arr

    n_feat = X_arr.shape[1]
    effective_sensors = n_feat // features_per_sensor if n_feat % features_per_sensor == 0 else n_sensors
    if effective_sensors * features_per_sensor != n_feat:
        return X_arr, y_arr, w_arr

    rng = np.random.default_rng(seed)
    hi = max(min_drop + 1, min(max_drop + 1, effective_sensors))

    Xs = [X_arr]
    ys = [y_arr]
    ws = [w_arr]

    for _ in range(n_copies):
        Xd = X_arr.copy()
        n_rows = Xd.shape[0]
        n_drop = rng.integers(min_drop, hi, size=n_rows)
        rand_s = rng.random((n_rows, effective_sensors))
        ranks = np.argsort(np.argsort(rand_s, axis=1), axis=1)
        drop_sensor = ranks < n_drop[:, None]
        drop_feat = np.repeat(drop_sensor, features_per_sensor, axis=1)
        Xd[drop_feat] = np.nan
        Xs.append(Xd)
        ys.append(y_arr)
        ws.append(w_arr)

    return np.vstack(Xs), np.concatenate(ys), np.concatenate(ws)


def predict_from_probs(
    probs: np.ndarray,
    normal_col: int = 0,
    warning_threshold: float = 0.45,
) -> np.ndarray:
    """
    Hierarchical prediction aligned with the WARNING threshold.

    If P(Abnormal) = 1 - P(Normal) >= warning_threshold, choose the highest-probability
    abnormal class (excluding normal_col); otherwise predict normal_col.
    """
    p = np.asarray(probs, dtype=np.float64)
    if p.ndim != 2 or len(p) == 0:
        return np.empty((0,), dtype=np.int32)

    p_abn = 1.0 - p[:, normal_col]
    abn_only = p.copy()
    abn_only[:, normal_col] = -1.0
    top_abn = np.argmax(abn_only, axis=1)
    return np.where(p_abn >= warning_threshold, top_abn, normal_col).astype(np.int32)


class HierarchicalOilWellModel:
    """Two-Stage Hierarchical LightGBM + XGBoost Classifier with NaN sensor-dropout."""

    algorithm_name = ALGORITHM_NAME

    def __init__(
        self,
        num_classes: int,
        normal_col: int = 0,
        warning_threshold: float = 0.45,
        random_seed: int = 42,
        s1_dropout_copies: int = 1,
        s2_dropout_copies: int = 2,
        s2_weight_power: float = 0.30,
        s2_weight_cap: float = 15.0,
        n_estimators_lgb: int = 220,
        n_estimators_xgb: int = 200,
        n_sensors: int = 11,
        features_per_sensor: int = 6,
    ):
        self.num_classes = int(num_classes)
        self.normal_col = int(normal_col)
        self.warning_threshold = float(warning_threshold)
        self.random_seed = int(random_seed)
        self.s1_dropout_copies = int(s1_dropout_copies)
        self.s2_dropout_copies = int(s2_dropout_copies)
        self.s2_weight_power = float(s2_weight_power)
        self.s2_weight_cap = float(s2_weight_cap)
        self.n_estimators_lgb = int(n_estimators_lgb)
        self.n_estimators_xgb = int(n_estimators_xgb)
        self.n_sensors = int(n_sensors)
        self.features_per_sensor = int(features_per_sensor)

        self.stage1_lgb: Optional[lgb.LGBMClassifier] = None
        self.stage1_xgb: Optional[xgb.XGBClassifier] = None
        self.stage2_lgb: Optional[lgb.LGBMClassifier] = None
        self.stage2_xgb: Optional[xgb.XGBClassifier] = None
        self.abn_classes_: List[int] = []
        self._single_abn_class: Optional[int] = None

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        X_aux_abn: Optional[np.ndarray] = None,
        y_aux_abn: Optional[np.ndarray] = None,
        aux_weight: float = 0.25,
    ) -> "HierarchicalOilWellModel":
        """Fit Stage 1 (binary on real data) and Stage 2 (fault-type on abnormal data)."""
        X_arr = np.asarray(X, dtype=np.float32)
        y_arr = np.asarray(y, dtype=np.int32)

        # ---- Stage 1: Binary Abnormal Detector (real training wells only) ----
        y_bin = (y_arr != self.normal_col).astype(np.int32)
        w1_base = compute_sample_weight("balanced", y=y_bin).astype(np.float32)
        X_s1, y_s1, w_s1 = apply_nan_sensor_dropout(
            X_arr,
            y_bin,
            w1_base,
            n_sensors=self.n_sensors,
            features_per_sensor=self.features_per_sensor,
            n_copies=self.s1_dropout_copies,
            seed=self.random_seed,
        )

        self.stage1_lgb = lgb.LGBMClassifier(
            objective="binary",
            n_estimators=self.n_estimators_lgb,
            num_leaves=31,
            max_depth=6,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.6,
            min_child_samples=40,
            reg_alpha=1.5,
            reg_lambda=5.0,
            n_jobs=-1,
            random_state=self.random_seed,
            verbose=-1,
        )
        self.stage1_lgb.fit(X_s1, y_s1, sample_weight=w_s1)

        self.stage1_xgb = xgb.XGBClassifier(
            objective="binary:logistic",
            eval_metric="logloss",
            tree_method="hist",
            n_estimators=self.n_estimators_xgb,
            max_depth=5,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.6,
            min_child_weight=25,
            reg_alpha=1.5,
            reg_lambda=5.0,
            n_jobs=-1,
            random_state=self.random_seed,
        )
        self.stage1_xgb.fit(X_s1, y_s1, sample_weight=w_s1, verbose=False)

        # ---- Stage 2: Fault-Type Classifier (abnormal windows only + optional aux) ----
        abn_mask = y_arr != self.normal_col
        X_abn_real = X_arr[abn_mask]
        y_abn_real = y_arr[abn_mask]

        if (
            X_aux_abn is not None
            and y_aux_abn is not None
            and len(X_aux_abn) > 0
            and aux_weight > 0.0
        ):
            X_aux_arr = np.asarray(X_aux_abn, dtype=np.float32)
            y_aux_arr = np.asarray(y_aux_abn, dtype=np.int32)
            # Keep only auxiliary abnormal labels (never normal_col)
            valid_aux = y_aux_arr != self.normal_col
            X_aux_arr = X_aux_arr[valid_aux]
            y_aux_arr = y_aux_arr[valid_aux]
        else:
            X_aux_arr = None
            y_aux_arr = None

        if X_aux_arr is not None and len(X_aux_arr) > 0:
            X_comb = np.vstack([X_abn_real, X_aux_arr])
            y_comb = np.concatenate([y_abn_real, y_aux_arr])
            src_w = np.concatenate(
                [
                    np.ones(len(y_abn_real), dtype=np.float32),
                    np.full(len(y_aux_arr), float(aux_weight), dtype=np.float32),
                ]
            )
        else:
            X_comb = X_abn_real
            y_comb = y_abn_real
            src_w = np.ones(len(y_abn_real), dtype=np.float32)

        self.abn_classes_ = [int(c) for c in sorted(np.unique(y_comb).tolist())]
        n_abn = len(self.abn_classes_)

        if n_abn == 0:
            raise ValueError("Cannot train Stage 2: no abnormal windows present in training set.")
        if n_abn == 1:
            self._single_abn_class = self.abn_classes_[0]
            self.stage2_lgb = None
            self.stage2_xgb = None
            return self

        self._single_abn_class = None
        cls_to_local = {c: i for i, c in enumerate(self.abn_classes_)}
        y_loc = np.array([cls_to_local[int(c)] for c in y_comb], dtype=np.int32)

        cw = compute_sample_weight("balanced", y=y_loc)
        cw = np.power(cw, self.s2_weight_power)
        min_cw = float(np.min(cw))
        if min_cw > 0:
            cw = np.minimum(cw, min_cw * self.s2_weight_cap)
        w2_base = (cw * src_w).astype(np.float32)
        mean_w2 = float(np.mean(w2_base))
        if mean_w2 > 0:
            w2_base = w2_base / mean_w2

        X_s2, y_s2, w_s2 = apply_nan_sensor_dropout(
            X_comb,
            y_loc,
            w2_base,
            n_sensors=self.n_sensors,
            features_per_sensor=self.features_per_sensor,
            n_copies=self.s2_dropout_copies,
            seed=self.random_seed + 59,
        )

        self.stage2_lgb = lgb.LGBMClassifier(
            objective="multiclass",
            num_class=n_abn,
            n_estimators=self.n_estimators_lgb,
            num_leaves=31,
            max_depth=6,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.5,
            min_child_samples=40,
            reg_alpha=2.0,
            reg_lambda=8.0,
            n_jobs=-1,
            random_state=self.random_seed,
            verbose=-1,
        )
        self.stage2_lgb.fit(X_s2, y_s2, sample_weight=w_s2)

        self.stage2_xgb = xgb.XGBClassifier(
            objective="multi:softprob",
            num_class=n_abn,
            eval_metric="mlogloss",
            tree_method="hist",
            n_estimators=self.n_estimators_xgb,
            max_depth=5,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.5,
            min_child_weight=25,
            reg_alpha=2.0,
            reg_lambda=8.0,
            n_jobs=-1,
            random_state=self.random_seed,
        )
        self.stage2_xgb.fit(X_s2, y_s2, sample_weight=w_s2, verbose=False)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Return combined (N, num_classes) posterior probabilities."""
        if self.stage1_lgb is None or self.stage1_xgb is None:
            raise RuntimeError("HierarchicalOilWellModel is not fitted or loaded.")

        X_arr = np.asarray(X, dtype=np.float32)
        n = len(X_arr)
        probs = np.zeros((n, self.num_classes), dtype=np.float64)
        if n == 0:
            return probs

        p_abn_lgb = np.asarray(self.stage1_lgb.predict_proba(X_arr)[:, 1], dtype=np.float64)
        p_abn_xgb = np.asarray(self.stage1_xgb.predict_proba(X_arr)[:, 1], dtype=np.float64)
        p_abn = np.clip(0.5 * p_abn_lgb + 0.5 * p_abn_xgb, 0.0, 1.0)

        probs[:, self.normal_col] = 1.0 - p_abn

        if self._single_abn_class is not None:
            probs[:, self._single_abn_class] = p_abn
        else:
            assert self.stage2_lgb is not None and self.stage2_xgb is not None
            pf_lgb = np.asarray(self.stage2_lgb.predict_proba(X_arr), dtype=np.float64)
            pf_xgb = np.asarray(self.stage2_xgb.predict_proba(X_arr), dtype=np.float64)
            p_fault = np.clip(0.5 * pf_lgb + 0.5 * pf_xgb, 0.0, 1.0)
            row_sum = p_fault.sum(axis=1, keepdims=True)
            p_fault = np.divide(p_fault, row_sum, out=np.full_like(p_fault, 1.0 / p_fault.shape[1]), where=row_sum > 0)
            for local_i, cls_col in enumerate(self.abn_classes_):
                probs[:, cls_col] = p_abn * p_fault[:, local_i]

        probs = np.clip(probs, 0.0, 1.0)
        tot = probs.sum(axis=1, keepdims=True)
        probs = np.divide(probs, tot, out=probs, where=tot > 0)
        return probs

    def predict(self, X: np.ndarray, warning_threshold: Optional[float] = None) -> np.ndarray:
        """Predict class indices aligned with the early-warning abnormal threshold."""
        thresh = self.warning_threshold if warning_threshold is None else float(warning_threshold)
        probs = self.predict_proba(X)
        return predict_from_probs(probs, normal_col=self.normal_col, warning_threshold=thresh)

    def get_hyperparameters(self) -> Dict[str, Any]:
        return {
            "s1_dropout_copies": self.s1_dropout_copies,
            "s2_dropout_copies": self.s2_dropout_copies,
            "s2_weight_power": self.s2_weight_power,
            "s2_weight_cap": self.s2_weight_cap,
            "n_estimators_lgb": self.n_estimators_lgb,
            "n_estimators_xgb": self.n_estimators_xgb,
            "warning_threshold": self.warning_threshold,
            "random_seed": self.random_seed,
        }

    def save(self, model_dir: Path | str) -> None:
        """Save all ensemble components and metadata into model_dir."""
        d = Path(model_dir)
        d.mkdir(parents=True, exist_ok=True)
        if self.stage1_lgb is None or self.stage1_xgb is None:
            raise RuntimeError("Cannot save an unfitted HierarchicalOilWellModel.")

        self.stage1_xgb.save_model(str(d / "stage1_xgb.json"))
        joblib.dump(self.stage1_lgb, d / "stage1_lgb.joblib")

        if self._single_abn_class is None and self.stage2_xgb is not None and self.stage2_lgb is not None:
            self.stage2_xgb.save_model(str(d / "stage2_xgb.json"))
            joblib.dump(self.stage2_lgb, d / "stage2_lgb.joblib")

        meta = {
            "algorithm": self.algorithm_name,
            "num_classes": self.num_classes,
            "normal_col": self.normal_col,
            "warning_threshold": self.warning_threshold,
            "abn_classes": self.abn_classes_,
            "single_abn_class": self._single_abn_class,
            "n_sensors": self.n_sensors,
            "features_per_sensor": self.features_per_sensor,
            "hyperparameters": self.get_hyperparameters(),
        }
        with (d / "hierarchical_meta.json").open("w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)

    @classmethod
    def load(cls, model_dir: Path | str) -> "HierarchicalOilWellModel":
        """Load a saved HierarchicalOilWellModel from model_dir."""
        d = Path(model_dir)
        meta_path = d / "hierarchical_meta.json"
        if not meta_path.exists():
            raise FileNotFoundError(f"Hierarchical model metadata not found at {meta_path}")

        with meta_path.open("r", encoding="utf-8") as f:
            meta = json.load(f)

        hp = meta.get("hyperparameters", {})
        inst = cls(
            num_classes=int(meta["num_classes"]),
            normal_col=int(meta.get("normal_col", 0)),
            warning_threshold=float(meta.get("warning_threshold", 0.45)),
            random_seed=int(hp.get("random_seed", 42)),
            s1_dropout_copies=int(hp.get("s1_dropout_copies", 1)),
            s2_dropout_copies=int(hp.get("s2_dropout_copies", 2)),
            s2_weight_power=float(hp.get("s2_weight_power", 0.30)),
            s2_weight_cap=float(hp.get("s2_weight_cap", 15.0)),
            n_estimators_lgb=int(hp.get("n_estimators_lgb", 220)),
            n_estimators_xgb=int(hp.get("n_estimators_xgb", 200)),
            n_sensors=int(meta.get("n_sensors", 11)),
            features_per_sensor=int(meta.get("features_per_sensor", 6)),
        )
        inst.abn_classes_ = [int(c) for c in meta.get("abn_classes", [])]
        inst._single_abn_class = meta.get("single_abn_class", None)

        s1_xgb = xgb.XGBClassifier()
        s1_xgb.load_model(str(d / "stage1_xgb.json"))
        inst.stage1_xgb = s1_xgb
        inst.stage1_lgb = joblib.load(d / "stage1_lgb.joblib")

        if inst._single_abn_class is None:
            s2_xgb = xgb.XGBClassifier()
            s2_xgb.load_model(str(d / "stage2_xgb.json"))
            inst.stage2_xgb = s2_xgb
            inst.stage2_lgb = joblib.load(d / "stage2_lgb.joblib")

        return inst
