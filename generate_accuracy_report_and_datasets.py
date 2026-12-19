"""
Generate comprehensive Accuracy Reports (Markdown, HTML, Excel-ready CSV tables)
and organize all 3W Dataset 2.0.0 files + processed ML tables + Excel CSV samples
into a separate, clearly labelled folder: Datasets_For_Viewing/

Strictly read-only with respect to data/raw/, data/processed/, and models/.
"""

from __future__ import annotations

import csv
import html
import json
import re
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    roc_auc_score,
)

from ml.dataset import load_config, resolve_path
from ml.hierarchical_model import HierarchicalOilWellModel, predict_from_probs

ROOT = Path(__file__).resolve().parent
VIEW_DIR = ROOT / "Datasets_For_Viewing"
TABLES_DIR = ROOT / "reports" / "accuracy_tables"

OLD_BASELINE = {
    "algorithm": "Single XGBoost Classifier (v2.0.0)",
    "accuracy": 0.2805,
    "weighted_f1": 0.1774,
    "macro_f1": 0.1018,
    "abnormal_recall": 0.4255,
    "fnr": 0.5745,
    "fpr": 0.0350,
    "binary_roc_auc": 0.9051,
    "binary_pr_auc": 0.9511,
    "early_warning_detected": "139 / 197 (70.6%)",
    "early_lead_count": 4,
    "cross_well_accuracy": 0.3872,
    "cross_well_macro_f1": 0.1975,
}

OLD_PER_WELL = {
    "WELL-00004": 0.1943,
    "WELL-00006": 0.9526,
    "WELL-00010": 0.0119,
    "WELL-00014": 0.0247,
    "WELL-00016": 0.4112,
    "WELL-00026": 0.3967,
}


def sanitize_name(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "_", name.strip()).strip("_")


def format_ts_tag(raw_ts: str) -> str:
    m = re.match(r"^(\d{4})(\d{2})(\d{2})(\d{2})(\d{2})(\d{2})$", raw_ts)
    if m:
        y, mo, d, h, mi, s = m.groups()
        return f"{y}-{mo}-{d}_{h}-{mi}-{s}"
    return raw_ts


def write_csv(path: Path, fieldnames: List[str], rows: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def decode_event_label(raw_lbl: Any, class_names: Dict[int, str]) -> str:
    try:
        if pd.isna(raw_lbl):
            return "Unlabeled / Missing"
        v = int(raw_lbl)
    except Exception:
        return "Unlabeled / Missing"
    if v >= 100:
        base = class_names.get(v - 100, f"Event {v - 100}")
        return f"Transient: {base}"
    return class_names.get(v, f"Event {v}")


def build_accuracy_reports(cfg: Dict[str, Any]) -> Dict[str, Any]:
    TABLES_DIR.mkdir(parents=True, exist_ok=True)

    metrics_path = resolve_path(cfg["paths"]["metrics_dir"]) / "evaluation_summary.json"
    with metrics_path.open("r", encoding="utf-8") as f:
        ev = json.load(f)

    proc_dir = resolve_path(cfg["dataset"]["processed_dir"])
    prep_dir = resolve_path(cfg["paths"]["preprocessing_dir"])
    model_dir = resolve_path(cfg["paths"]["xgboost_model_dir"])
    class_names = {int(k): str(v) for k, v in cfg["dataset"]["class_names"].items()}

    meta = pd.read_parquet(proc_dir / "window_metadata.parquet")
    feats = pd.read_parquet(proc_dir / "feature_matrix.parquet")
    le = joblib.load(prep_dir / "label_encoder.joblib")
    normal_col = int(np.where(le.classes_ == 0)[0][0])
    warn_thresh = float(cfg.get("model", {}).get("warning_threshold", 0.45))

    te_mask = (meta["split"] == "test").to_numpy()
    meta_te = meta.loc[te_mask].reset_index(drop=True)
    X_te = feats.loc[te_mask].to_numpy(dtype=np.float32)
    y_te = le.transform(meta_te["target_class"].to_numpy())
    y_te_orig = meta_te["target_class"].to_numpy(dtype=int)

    model = HierarchicalOilWellModel.load(model_dir)
    probs = model.predict_proba(X_te)
    pred = predict_from_probs(probs, normal_col=normal_col, warning_threshold=warn_thresh)
    p_abn = 1.0 - probs[:, normal_col]

    tm = ev["test_metrics"]
    cw = ev["cross_well"]
    ew = ev["early_warning"]
    ds = ev["dataset"]
    sp = ev["splits"]
    lt = ew["lead_time_stats"]
    gs = ev["global_shap"]

    # 1. overall_summary.csv
    overall_rows = [
        {"Metric": "Algorithm", "Old_v2_0_0_Single_XGBoost": OLD_BASELINE["algorithm"], "New_v2_1_0_Hierarchical": ev["model"]["algorithm"], "Change": "Upgraded architecture"},
        {"Metric": "Unseen 10-Class Accuracy (%)", "Old_v2_0_0_Single_XGBoost": f"{OLD_BASELINE['accuracy']*100:.2f}", "New_v2_1_0_Hierarchical": f"{tm['accuracy']*100:.2f}", "Change": f"{(tm['accuracy']-OLD_BASELINE['accuracy'])*100:+.2f} pts"},
        {"Metric": "Unseen Weighted F1 (%)", "Old_v2_0_0_Single_XGBoost": f"{OLD_BASELINE['weighted_f1']*100:.2f}", "New_v2_1_0_Hierarchical": f"{tm['weighted_f1']*100:.2f}", "Change": f"{(tm['weighted_f1']-OLD_BASELINE['weighted_f1'])*100:+.2f} pts"},
        {"Metric": "Unseen Macro F1 (%)", "Old_v2_0_0_Single_XGBoost": f"{OLD_BASELINE['macro_f1']*100:.2f}", "New_v2_1_0_Hierarchical": f"{tm['macro_f1']*100:.2f}", "Change": f"{(tm['macro_f1']-OLD_BASELINE['macro_f1'])*100:+.2f} pts"},
        {"Metric": "Unseen Macro Precision (%)", "Old_v2_0_0_Single_XGBoost": "N/A", "New_v2_1_0_Hierarchical": f"{tm['precision']*100:.2f}", "Change": "-"},
        {"Metric": "Unseen Macro Recall (%)", "Old_v2_0_0_Single_XGBoost": "N/A", "New_v2_1_0_Hierarchical": f"{tm['recall']*100:.2f}", "Change": "-"},
        {"Metric": "Abnormal Detection Recall (%)", "Old_v2_0_0_Single_XGBoost": f"{OLD_BASELINE['abnormal_recall']*100:.2f}", "New_v2_1_0_Hierarchical": f"{tm['abnormal_detection_recall']*100:.2f}", "Change": f"{(tm['abnormal_detection_recall']-OLD_BASELINE['abnormal_recall'])*100:+.2f} pts"},
        {"Metric": "Missed-Event Rate FNR (%)", "Old_v2_0_0_Single_XGBoost": f"{OLD_BASELINE['fnr']*100:.2f}", "New_v2_1_0_Hierarchical": f"{tm['missed_event_rate']*100:.2f}", "Change": f"{(tm['missed_event_rate']-OLD_BASELINE['fnr'])*100:+.2f} pts"},
        {"Metric": "Normal False-Alarm Rate FPR (%)", "Old_v2_0_0_Single_XGBoost": f"{OLD_BASELINE['fpr']*100:.2f}", "New_v2_1_0_Hierarchical": f"{tm['false_alarm_rate']*100:.2f}", "Change": f"{(tm['false_alarm_rate']-OLD_BASELINE['fpr'])*100:+.2f} pts"},
        {"Metric": "Binary Abnormal ROC-AUC", "Old_v2_0_0_Single_XGBoost": f"{OLD_BASELINE['binary_roc_auc']:.4f}", "New_v2_1_0_Hierarchical": f"{tm['binary_roc_auc']:.4f}", "Change": f"{tm['binary_roc_auc']-OLD_BASELINE['binary_roc_auc']:+.4f}"},
        {"Metric": "Binary Abnormal PR-AUC", "Old_v2_0_0_Single_XGBoost": f"{OLD_BASELINE['binary_pr_auc']:.4f}", "New_v2_1_0_Hierarchical": f"{tm['binary_pr_auc']:.4f}", "Change": f"{tm['binary_pr_auc']-OLD_BASELINE['binary_pr_auc']:+.4f}"},
        {"Metric": "Early-Warning Recordings Detected", "Old_v2_0_0_Single_XGBoost": OLD_BASELINE["early_warning_detected"], "New_v2_1_0_Hierarchical": f"{ew['detected_early']+ew['detected_late']+ew['detected_no_lead_time']} / {ew['total_event_recordings']} ({(ew['detected_early']+ew['detected_late']+ew['detected_no_lead_time'])/max(1,ew['total_event_recordings'])*100:.1f}%)", "Change": f"+{(ew['detected_early']+ew['detected_late']+ew['detected_no_lead_time'])-139} caught"},
        {"Metric": "Early Detections w/ Measurable Lead Time", "Old_v2_0_0_Single_XGBoost": str(OLD_BASELINE["early_lead_count"]), "New_v2_1_0_Hierarchical": f"{lt['count']} (median {lt['median_minutes']} min)", "Change": f"+{lt['count']-OLD_BASELINE['early_lead_count']} early"},
        {"Metric": "5-Fold Cross-Well Accuracy (%)", "Old_v2_0_0_Single_XGBoost": f"{OLD_BASELINE['cross_well_accuracy']*100:.2f}", "New_v2_1_0_Hierarchical": f"{cw['overall']['accuracy']*100:.2f}", "Change": f"{(cw['overall']['accuracy']-OLD_BASELINE['cross_well_accuracy'])*100:+.2f} pts"},
        {"Metric": "5-Fold Cross-Well Macro F1 (%)", "Old_v2_0_0_Single_XGBoost": f"{OLD_BASELINE['cross_well_macro_f1']*100:.2f}", "New_v2_1_0_Hierarchical": f"{cw['overall']['macro_f1']*100:.2f}", "Change": f"{(cw['overall']['macro_f1']-OLD_BASELINE['cross_well_macro_f1'])*100:+.2f} pts"},
    ]
    write_csv(
        TABLES_DIR / "overall_summary.csv",
        ["Metric", "Old_v2_0_0_Single_XGBoost", "New_v2_1_0_Hierarchical", "Change"],
        overall_rows,
    )

    # 2. per_unseen_well_accuracy.csv
    well_rows = []
    for wid in sorted(meta_te["well_id"].unique()):
        m = (meta_te["well_id"] == wid).to_numpy()
        yw, pw, yw_o = y_te[m], pred[m], y_te_orig[m]
        yb = (yw != normal_col).astype(int)
        acc = float(accuracy_score(yw, pw))
        wf1 = float(f1_score(yw, pw, average="weighted", zero_division=0))
        broc = float(roc_auc_score(yb, p_abn[m])) if len(np.unique(yb)) == 2 else None
        bpr = float(average_precision_score(yb, p_abn[m])) if len(np.unique(yb)) == 2 else None
        rec45 = float(np.mean(pw[yb == 1] != normal_col)) if np.any(yb == 1) else None
        fpr45 = float(np.mean(pw[yb == 0] != normal_col)) if np.any(yb == 0) else None
        classes_str = ", ".join(f"C{c}" for c in sorted(np.unique(yw_o).tolist()))
        old_acc = OLD_PER_WELL.get(str(wid))
        well_rows.append(
            {
                "Well_ID": str(wid),
                "Recordings": int(meta_te.loc[m, "recording_id"].nunique()),
                "Windows": int(m.sum()),
                "Old_Accuracy_Pct": f"{old_acc*100:.2f}" if old_acc is not None else "",
                "New_Accuracy_Pct": f"{acc*100:.2f}",
                "Change_Pts": f"{(acc-old_acc)*100:+.2f}" if old_acc is not None else "",
                "Weighted_F1_Pct": f"{wf1*100:.2f}",
                "Binary_ROC_AUC": f"{broc:.4f}" if broc is not None else "N/A",
                "Binary_PR_AUC": f"{bpr:.4f}" if bpr is not None else "N/A",
                "Abnormal_Recall_At_0.45_Pct": f"{rec45*100:.1f}" if rec45 is not None else "N/A",
                "Normal_FPR_At_0.45_Pct": f"{fpr45*100:.1f}" if fpr45 is not None else "N/A",
                "True_Classes": classes_str,
            }
        )
    write_csv(
        TABLES_DIR / "per_unseen_well_accuracy.csv",
        list(well_rows[0].keys()),
        well_rows,
    )

    # 3. per_class_metrics.csv
    class_rows = []
    for c_info in tm["per_class"]:
        cid = int(c_info["class_id"])
        yc = (y_te_orig == cid).astype(int)
        enc_col = int(le.transform([cid])[0])
        roc_c = float(roc_auc_score(yc, probs[:, enc_col])) if len(np.unique(yc)) == 2 else None
        pr_c = float(average_precision_score(yc, probs[:, enc_col])) if len(np.unique(yc)) == 2 else None
        class_rows.append(
            {
                "Class_ID": f"C{cid}",
                "Event_Name": c_info["class_name"],
                "Support_Windows": int(c_info["support"]),
                "Precision": f"{c_info['precision']:.4f}",
                "Recall": f"{c_info['recall']:.4f}",
                "F1_Score": f"{c_info['f1_score']:.4f}",
                "ROC_AUC": f"{roc_c:.4f}" if roc_c is not None else "N/A",
                "PR_AUC": f"{pr_c:.4f}" if pr_c is not None else "N/A",
            }
        )
    write_csv(
        TABLES_DIR / "per_class_metrics.csv",
        list(class_rows[0].keys()),
        class_rows,
    )

    # 4. confusion_matrix_10x10.csv
    cm = np.asarray(tm["confusion_matrix"], dtype=int)
    lbls = [f"C{c['class_id']}_{sanitize_name(c['class_name'])[:18]}" for c in tm["class_labels"]]
    cm_rows = []
    for r_idx, row_lbl in enumerate(tm["class_labels"]):
        rec: Dict[str, Any] = {
            "Actual_Class": f"C{row_lbl['class_id']} - {row_lbl['class_name']}"
        }
        for c_idx, col_lbl in enumerate(lbls):
            rec[col_lbl] = int(cm[r_idx, c_idx])
        rec["Row_Total"] = int(cm[r_idx].sum())
        cm_rows.append(rec)
    write_csv(
        TABLES_DIR / "confusion_matrix_10x10.csv",
        ["Actual_Class"] + lbls + ["Row_Total"],
        cm_rows,
    )

    # 5. cross_well_40_wells.csv
    cw_rows = []
    for w in cw["per_well_results"]:
        cw_rows.append(
            {
                "Well_ID": w["well_id"],
                "Holdout_Split": w["split"].upper(),
                "Recordings": int(w["num_recordings"]),
                "Windows": int(w["num_windows"]),
                "CV_Accuracy_Pct": f"{w['accuracy']*100:.2f}",
                "CV_Weighted_F1_Pct": f"{w['weighted_f1']*100:.2f}",
            }
        )
    write_csv(
        TABLES_DIR / "cross_well_40_wells.csv",
        list(cw_rows[0].keys()),
        cw_rows,
    )

    # 6. early_warning_summary.csv
    ew_rows = [
        {"Metric": "Total Unseen Recordings Evaluated", "Value": ew["total_recordings"]},
        {"Metric": "Abnormal Event Recordings", "Value": ew["total_event_recordings"]},
        {"Metric": "Normal-Only Recordings", "Value": ew["total_normal_recordings"]},
        {"Metric": "Detected Early (Before Steady-State Onset)", "Value": ew["detected_early"]},
        {"Metric": "Detected Late", "Value": ew["detected_late"]},
        {"Metric": "Detected (No Eligible Pre-Event Baseline/Onset)", "Value": ew["detected_no_lead_time"]},
        {"Metric": "Total Abnormal Recordings Detected", "Value": ew["detected_early"] + ew["detected_late"] + ew["detected_no_lead_time"]},
        {"Metric": "Missed Abnormal Recordings", "Value": ew["missed_events"]},
        {"Metric": "Normal-Only False Critical Warnings", "Value": ew["false_warnings"]},
        {"Metric": "Normal-Only Recording False-Alarm Rate (%)", "Value": f"{ew['normal_false_alarm_rate']*100:.2f}"},
        {"Metric": "Measurable Lead-Time Count (n)", "Value": lt["count"]},
        {"Metric": "Lead-Time Mean (minutes)", "Value": lt["mean_minutes"]},
        {"Metric": "Lead-Time Median (minutes)", "Value": lt["median_minutes"]},
        {"Metric": "Lead-Time Min (seconds)", "Value": lt["min_seconds"]},
        {"Metric": "Lead-Time Max (seconds)", "Value": lt["max_seconds"]},
    ]
    write_csv(TABLES_DIR / "early_warning_summary.csv", ["Metric", "Value"], ew_rows)

    # ---- Build Markdown Report ----
    gen_ts = datetime.now(timezone.utc).isoformat()
    md_lines = [
        "# Comprehensive Accuracy Report — Oil-Well Early-Warning System",
        "",
        f"**Generated (UTC):** `{gen_ts}`  ",
        f"**Evaluation Artifact Timestamp (UTC):** `{ev['evaluated_at_utc']}`  ",
        f"**ML Algorithm:** `{ev['model']['algorithm']}` (LightGBM `{ev['model'].get('lightgbm_version', 'N/A')}` + XGBoost `{ev['model'].get('xgboost_version', 'N/A')}`)  ",
        f"**Dataset:** {ds['name']} v{ds['version']} (`{ds['num_wells']}` real wells, `{ds['num_recordings']}` real recordings, `{ds['total_raw_observations']:,}` raw 1 Hz rows)  ",
        f"**Stage-2 Training Augmentation:** `{ev['model'].get('aux_sim_drawn_windows', 0):,}` auxiliary `SIMULATED_*` / `DRAWN_*` abnormal windows (strictly training-only, never in test or CV folds)  ",
        f"**Disclaimer:** `{ev['severity_disclaimer']}`",
        "",
        "---",
        "",
        "## 1. Executive Summary (Before vs. After Model Upgrade)",
        "",
        f"Evaluated strictly on **{sp['test']['num_wells']} completely unseen real offshore wells** (`{sp['test']['num_windows']:,}` windows, **0 well overlap** with the `{sp['train']['num_wells']}` training wells / `{sp['train']['num_windows']:,}` windows):",
        "",
        "| Metric | Old v2.0.0 Single XGBoost | New v2.1.0 Hierarchical LGB+XGB | Change |",
        "|---|---:|---:|---:|",
    ]
    for r in overall_rows[1:]:
        md_lines.append(f"| {r['Metric']} | {r['Old_v2_0_0_Single_XGBoost']} | **{r['New_v2_1_0_Hierarchical']}** | {r['Change']} |")

    md_lines.extend([
        "",
        "---",
        "",
        "## 2. Per-Unseen-Well Holdout Accuracy Breakdown",
        "",
        "| Well ID | Recordings | Windows | Old Acc (%) | New Acc (%) | Change | Weighted F1 (%) | Binary ROC-AUC | Binary PR-AUC | Recall @ 0.45 | Normal FPR @ 0.45 | True Classes |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ])
    for r in well_rows:
        md_lines.append(
            f"| `{r['Well_ID']}` | {r['Recordings']} | {r['Windows']:,} | {r['Old_Accuracy_Pct']}% | **{r['New_Accuracy_Pct']}%** | {r['Change_Pts']} | {r['Weighted_F1_Pct']}% | {r['Binary_ROC_AUC']} | {r['Binary_PR_AUC']} | {r['Abnormal_Recall_At_0.45_Pct']}% | {r['Normal_FPR_At_0.45_Pct']}% | `{r['True_Classes']}` |"
        )

    md_lines.extend([
        "",
        "---",
        "",
        "## 3. Per-Class Performance (Unseen Test Wells, `n = 78,587`)",
        "",
        "| Class | Event Name | Support | Precision | Recall | F1-Score | ROC-AUC | PR-AUC |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ])
    for r in class_rows:
        md_lines.append(
            f"| **{r['Class_ID']}** | {r['Event_Name']} | {r['Support_Windows']:,} | {r['Precision']} | {r['Recall']} | **{r['F1_Score']}** | {r['ROC_AUC']} | {r['PR_AUC']} |"
        )

    md_lines.extend([
        "",
        "---",
        "",
        "## 4. 10×10 Confusion Matrix (Actual Rows × Predicted Columns)",
        "",
        "| Actual \\ Pred | " + " | ".join(f"C{c['class_id']}" for c in tm["class_labels"]) + " | Total |",
        "|---|" + "---:|" * (len(tm["class_labels"]) + 1),
    ])
    for r_idx, row_lbl in enumerate(tm["class_labels"]):
        vals = " | ".join(f"{int(cm[r_idx, c_idx]):,}" for c_idx in range(cm.shape[1]))
        md_lines.append(f"| **C{row_lbl['class_id']}** {row_lbl['class_name'][:20]} | {vals} | **{int(cm[r_idx].sum()):,}** |")

    md_lines.extend([
        "",
        "---",
        "",
        "## 5. 5-Fold Cross-Well Validation (All 40 Real Offshore Wells)",
        "",
        "| Fold | Test Wells | Test Windows | Accuracy (%) | Macro F1 (%) | Weighted F1 (%) | False-Alarm Rate (%) |",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for f_res in cw["folds"]:
        md_lines.append(
            f"| Fold {f_res['fold']} | {f_res['num_test_wells']} | {f_res['num_test_windows']:,} | {f_res['accuracy']*100:.2f}% | {f_res['macro_f1']*100:.2f}% | {f_res['weighted_f1']*100:.2f}% | {f_res['false_alarm_rate']*100:.2f}% |"
        )
    md_lines.append(
        f"| **Overall OOF** | **{cw['total_wells']}** | **{cw['overall']['num_samples']:,}** | **{cw['overall']['accuracy']*100:.2f}%** | **{cw['overall']['macro_f1']*100:.2f}%** | **{cw['overall']['weighted_f1']*100:.2f}%** | **{cw['overall']['false_alarm_rate']*100:.2f}%** |"
    )

    md_lines.extend([
        "",
        "---",
        "",
        "## 6. Recording-Level Early-Warning & Lead-Time Summary",
        "",
        "| Metric | Value |",
        "|---|---:|",
    ])
    for r in ew_rows:
        md_lines.append(f"| {r['Metric']} | **{r['Value']}** |")

    md_lines.extend([
        "",
        "---",
        "",
        "## 7. Global TreeSHAP Sensor Importance",
        "",
        f"Computed on `{gs['samples_used']:,}` unseen test windows (average of normalized Stage-1 & Stage-2 XGBoost SHAP importances):",
        "",
        "| Rank | Sensor | Group | Share of Influence (%) |",
        "|---:|---|---|---:|",
    ])
    for i, s in enumerate(gs["top_sensors"][:11], start=1):
        md_lines.append(f"| {i} | {s['label']} | {s['group']} | **{s['share_pct']:.1f}%** |")

    md_lines.extend([
        "",
        "---",
        "",
        "## 8. Visual Figures & Excel-Ready CSV Tables",
        "",
        "### Figures",
        "![Confusion Matrix](figures/confusion_matrix.png)",
        "",
        "![Cross-Well Accuracy](figures/cross_well_accuracy.png)",
        "",
        "![Global SHAP Importance](figures/global_shap.png)",
        "",
        "### Excel-Ready Metric CSV Tables (`reports/accuracy_tables/`)",
        "- `overall_summary.csv` — Before-vs-after headline metrics",
        "- `per_unseen_well_accuracy.csv` — Breakdown across all 6 unseen test wells",
        "- `per_class_metrics.csv` — Precision, Recall, F1, ROC-AUC, PR-AUC for C0–C9",
        "- `confusion_matrix_10x10.csv` — Full 10×10 confusion matrix",
        "- `cross_well_40_wells.csv` — 5-fold CV accuracy for all 40 real wells",
        "- `early_warning_summary.csv` — Recording-level early-warning & lead-time stats",
        "",
        "---",
        "",
        "## 9. Key Scientific Limitations",
        "- **Rare-class scarcity across real wells:** Several abnormal classes (`C1`, `C3`, `C6`) only exist in 1–2 real training wells, which limits exact multiclass fault naming on unseen wells such as `WELL-00014` (`C3 Severe Slugging`).",
        "- **Heterogeneous instrumentation:** Different offshore wells install different subsets of the 11 core sensors; NaN-preserving random sensor-dropout augmentation substantially mitigated the `WELL-00010` collapse (`1.19% → 65.34%`).",
        "- **False-alarm tradeoff:** Raising abnormal recall from `42.55%` to `82.22%` increased the window-level normal false-alarm rate from `3.50%` to `14.74%` (`10.6%` at the recording level).",
        "- **SHAP & Risk Disclaimer:** SHAP reflects model feature contribution, not proven physical causality. `Model-Derived Research Indicator - Not an Industrial Safety Threshold.`",
    ])

    md_path = ROOT / "reports" / "accuracy_report.md"
    md_path.write_text("\n".join(md_lines), encoding="utf-8")

    # ---- Build Standalone Print-Friendly HTML Report ----
    def table_html(headers: List[str], rows_data: List[List[str]]) -> str:
        th = "".join(f"<th>{html.escape(str(h))}</th>" for h in headers)
        trs = []
        for r in rows_data:
            tds = "".join(f"<td>{html.escape(str(v))}</td>" for v in r)
            trs.append(f"<tr>{tds}</tr>")
        return f"<table><thead><tr>{th}</tr></thead><tbody>{''.join(trs)}</tbody></table>"

    html_doc = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Oil-Well Early-Warning Accuracy Report (v2.1.0)</title>
<style>
  :root {{
    --bg: #09090b; --card: #121217; --border: #27272a;
    --text: #f4f4f5; --muted: #a1a1aa; --amber: #f59e0b; --emerald: #10b981; --rose: #f43f5e;
  }}
  * {{ box-sizing: border-box; }}
  body {{ font-family: "Segoe UI", Inter, system-ui, sans-serif; background: var(--bg); color: var(--text); margin: 0; padding: 28px; line-height: 1.5; }}
  .wrap {{ max-width: 1180px; margin: 0 auto; }}
  h1 {{ font-size: 26px; margin: 0 0 6px; color: #fff; }}
  h2 {{ font-size: 18px; margin: 28px 0 10px; color: var(--amber); border-bottom: 1px solid var(--border); padding-bottom: 6px; }}
  .sub {{ color: var(--muted); font-size: 13px; margin-bottom: 16px; }}
  .disclaimer {{ background: rgba(245,158,11,0.1); border: 1px solid rgba(245,158,11,0.4); color: #fde68a; padding: 10px 14px; border-radius: 10px; font-size: 13px; margin: 14px 0 22px; }}
  .kpis {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(175px, 1fr)); gap: 12px; margin: 18px 0; }}
  .kpi {{ background: var(--card); border: 1px solid var(--border); border-radius: 12px; padding: 14px; }}
  .kpi .lbl {{ font-size: 11px; color: var(--muted); text-transform: uppercase; letter-spacing: 0.05em; }}
  .kpi .val {{ font-size: 24px; font-weight: 700; margin-top: 4px; font-family: Consolas, monospace; }}
  .kpi .delta {{ font-size: 12px; color: var(--emerald); margin-top: 2px; }}
  table {{ width: 100%; border-collapse: collapse; background: var(--card); border: 1px solid var(--border); border-radius: 10px; overflow: hidden; font-size: 12.5px; margin: 10px 0 18px; }}
  th, td {{ padding: 8px 10px; border-bottom: 1px solid var(--border); text-align: left; }}
  th {{ background: #18181f; color: #e4e4e7; font-weight: 600; }}
  tr:last-child td {{ border-bottom: none; }}
  .figs {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(320px, 1fr)); gap: 16px; margin-top: 12px; }}
  .fig {{ background: #fff; border-radius: 10px; padding: 10px; }}
  .fig img {{ width: 100%; height: auto; display: block; }}
  .fig-cap {{ color: #18181b; font-size: 12px; font-weight: 600; text-align: center; margin-top: 6px; }}
  @media print {{
    body {{ background: #fff; color: #111; padding: 10px; }}
    .kpi, table {{ background: #fff; border-color: #ccc; }}
    th {{ background: #eee; color: #111; }}
    h1, h2 {{ color: #111; }}
    .disclaimer {{ background: #fff7ed; color: #92400e; }}
  }}
</style>
</head>
<body>
<div class="wrap">
  <h1>Oil-Well Early-Warning System — Accuracy Report</h1>
  <div class="sub">
    Model: <strong>{html.escape(ev['model']['algorithm'])}</strong> &nbsp;|&nbsp;
    Dataset: {html.escape(ds['name'])} v{html.escape(ds['version'])} ({ds['num_wells']} real wells, {ds['num_recordings']} recordings) &nbsp;|&nbsp;
    Unseen Holdout: {sp['test']['num_wells']} wells / {sp['test']['num_windows']:,} windows &nbsp;|&nbsp;
    Generated: {html.escape(gen_ts)}
  </div>
  <div class="disclaimer"><strong>Mandatory Disclaimer:</strong> {html.escape(ev['severity_disclaimer'])}</div>

  <div class="kpis">
    <div class="kpi"><div class="lbl">Unseen 10-Class Accuracy</div><div class="val">{tm['accuracy']*100:.2f}%</div><div class="delta">was 28.05% (+{(tm['accuracy']-0.2805)*100:.2f} pts)</div></div>
    <div class="kpi"><div class="lbl">Weighted F1-Score</div><div class="val">{tm['weighted_f1']*100:.2f}%</div><div class="delta">was 17.74% (+{(tm['weighted_f1']-0.1774)*100:.2f} pts)</div></div>
    <div class="kpi"><div class="lbl">Macro F1-Score</div><div class="val">{tm['macro_f1']*100:.2f}%</div><div class="delta">was 10.18% (+{(tm['macro_f1']-0.1018)*100:.2f} pts)</div></div>
    <div class="kpi"><div class="lbl">Abnormal Recall</div><div class="val">{tm['abnormal_detection_recall']*100:.2f}%</div><div class="delta">FNR dropped 57.45% → {tm['missed_event_rate']*100:.2f}%</div></div>
    <div class="kpi"><div class="lbl">Binary ROC-AUC</div><div class="val">{tm['binary_roc_auc']:.4f}</div><div class="delta">PR-AUC: {tm['binary_pr_auc']:.4f}</div></div>
    <div class="kpi"><div class="lbl">5-Fold CV Macro F1</div><div class="val">{cw['overall']['macro_f1']*100:.2f}%</div><div class="delta">OOF Acc: {cw['overall']['accuracy']*100:.2f}%</div></div>
  </div>

  <h2>1. Before vs. After Model Upgrade</h2>
  {table_html(["Metric", "Old v2.0.0 Single XGBoost", "New v2.1.0 Hierarchical LGB+XGB", "Change"], [[r["Metric"], r["Old_v2_0_0_Single_XGBoost"], r["New_v2_1_0_Hierarchical"], r["Change"]] for r in overall_rows[1:]])}

  <h2>2. Per-Unseen-Well Accuracy Breakdown</h2>
  {table_html(list(well_rows[0].keys()), [[r[k] for k in well_rows[0].keys()] for r in well_rows])}

  <h2>3. Per-Class Metrics (Unseen Test Wells)</h2>
  {table_html(list(class_rows[0].keys()), [[r[k] for k in class_rows[0].keys()] for r in class_rows])}

  <h2>4. 10×10 Confusion Matrix</h2>
  {table_html(["Actual Class"] + [f"C{c['class_id']}" for c in tm["class_labels"]] + ["Row Total"], [[f"C{row_lbl['class_id']} - {row_lbl['class_name']}"] + [f"{int(cm[r_idx, c_idx]):,}" for c_idx in range(cm.shape[1])] + [f"{int(cm[r_idx].sum()):,}"] for r_idx, row_lbl in enumerate(tm["class_labels"])])}

  <h2>5. 5-Fold Cross-Well Validation (40 Real Wells)</h2>
  {table_html(["Fold", "Test Wells", "Test Windows", "Accuracy (%)", "Macro F1 (%)", "Weighted F1 (%)", "FPR (%)"], [[f"Fold {f['fold']}", f["num_test_wells"], f"{f['num_test_windows']:,}", f"{f['accuracy']*100:.2f}%", f"{f['macro_f1']*100:.2f}%", f"{f['weighted_f1']*100:.2f}%", f"{f['false_alarm_rate']*100:.2f}%"] for f in cw["folds"]] + [["Overall OOF", cw["total_wells"], f"{cw['overall']['num_samples']:,}", f"{cw['overall']['accuracy']*100:.2f}%", f"{cw['overall']['macro_f1']*100:.2f}%", f"{cw['overall']['weighted_f1']*100:.2f}%", f"{cw['overall']['false_alarm_rate']*100:.2f}%"]])}

  <h2>6. Recording-Level Early Warning &amp; Lead Time</h2>
  {table_html(["Metric", "Value"], [[r["Metric"], r["Value"]] for r in ew_rows])}

  <h2>7. Global TreeSHAP Top Sensors</h2>
  {table_html(["Rank", "Sensor", "Group", "Share (%)"], [[i, s["label"], s["group"], f"{s['share_pct']:.1f}%"] for i, s in enumerate(gs["top_sensors"][:11], start=1)])}

  <h2>8. Evaluation Charts</h2>
  <div class="figs">
    <div class="fig"><img src="figures/confusion_matrix.png" alt="Confusion Matrix" /><div class="fig-cap">10×10 Confusion Matrix (Unseen Wells)</div></div>
    <div class="fig"><img src="figures/cross_well_accuracy.png" alt="Cross-Well Accuracy" /><div class="fig-cap">5-Fold Cross-Well Accuracy (40 Real Wells)</div></div>
    <div class="fig"><img src="figures/global_shap.png" alt="Global SHAP Importance" /><div class="fig-cap">Global TreeSHAP Sensor Influence</div></div>
  </div>
</div>
</body>
</html>
"""
    html_path = ROOT / "reports" / "accuracy_report.html"
    html_path.write_text(html_doc, encoding="utf-8")
    print(f"[OK] Generated {md_path}")
    print(f"[OK] Generated {html_path}")
    print(f"[OK] Generated 6 Excel-ready CSV tables in {TABLES_DIR}")
    return ev


def build_labelled_dataset_library(cfg: Dict[str, Any]) -> Dict[str, int]:
    raw_root = resolve_path(cfg["dataset"]["raw_dir"]) / "3w_dataset_2.0.0"
    proc_dir = resolve_path(cfg["dataset"]["processed_dir"])
    class_names = {int(k): str(v) for k, v in cfg["dataset"]["class_names"].items()}

    # Build fresh viewing folder safely (only deletes Datasets_For_Viewing, NEVER data/raw/)
    if VIEW_DIR.exists():
        shutil.rmtree(VIEW_DIR)
    VIEW_DIR.mkdir(parents=True, exist_ok=True)

    with (proc_dir / "recording_catalog.json").open("r", encoding="utf-8") as f:
        catalog = json.load(f)
    rec_split_map: Dict[str, str] = {r["recording_id"]: str(r.get("split", "other")).lower() for r in catalog}
    well_split_map: Dict[str, str] = {r["well_id"]: str(r.get("split", "other")).lower() for r in catalog}

    all_parquets = sorted(raw_root.rglob("*.parquet"))
    index_rows: List[Dict[str, Any]] = []
    counts = {"test": 0, "train": 0, "simulated": 0, "hand_drawn": 0, "other": 0}
    sample_candidates: Dict[int, List[tuple]] = {c: [] for c in range(10)}
    seen_targets = set()

    for fp in all_parquets:
        parent = fp.parent.name
        if not parent.isdigit():
            continue
        cid = int(parent)
        cname = class_names.get(cid, f"Event_{cid}")
        csafe = sanitize_name(cname)
        class_folder = f"Class_{cid:02d}_{csafe}"
        stem = fp.stem
        upper = stem.upper()

        if upper.startswith("WELL-"):
            parts = stem.split("_", 1)
            well_id = parts[0].upper()
            ts_tag = format_ts_tag(parts[1]) if len(parts) > 1 else "unknown"
            rec_id = f"{cid}__{stem}"
            split = rec_split_map.get(rec_id, well_split_map.get(well_id, "train"))
            if split == "test":
                cat_folder = "01_Real_Unseen_Test_Wells"
                prefix = "TEST"
                source_type = "REAL"
                role = "Unseen Holdout Test Evaluation (Never Trained On)"
                counts["test"] += 1
            else:
                cat_folder = "02_Real_Training_Wells"
                prefix = "TRAIN"
                source_type = "REAL"
                role = "Primary Real Training Set (Stage 1 & Stage 2)"
                counts["train"] += 1
            labelled_name = f"{prefix}__Class{cid:02d}_{csafe}__{well_id}__{ts_tag}.parquet"
            sample_candidates[cid].append((0 if split == "test" else 1, fp, well_id, prefix))
        elif upper.startswith("SIMULATED"):
            cat_folder = "03_Simulated_Physics_Datasets_Aux_Training"
            split = "aux_train"
            source_type = "SIMULATED"
            well_id = stem
            ts_tag = "simulated"
            role = "Auxiliary Stage-2 Rare-Class Training Only (Up to 30/class)"
            labelled_name = f"SIMULATED__Class{cid:02d}_{csafe}__{stem}.parquet"
            counts["simulated"] += 1
        elif upper.startswith("DRAWN"):
            cat_folder = "04_Hand_Drawn_Datasets_Aux_Training"
            split = "aux_train"
            source_type = "HAND_DRAWN"
            well_id = stem
            ts_tag = "hand_drawn"
            role = "Auxiliary Stage-2 Rare-Class Training Only"
            labelled_name = f"HAND_DRAWN__Class{cid:02d}_{csafe}__{stem}.parquet"
            counts["hand_drawn"] += 1
        else:
            cat_folder = "04_Other_Datasets"
            split = "other"
            source_type = "OTHER"
            well_id = stem
            ts_tag = "other"
            role = "Unclassified"
            labelled_name = f"OTHER__Class{cid:02d}_{csafe}__{stem}.parquet"
            counts["other"] += 1

        dest_dir = VIEW_DIR / cat_folder / class_folder
        dest_dir.mkdir(parents=True, exist_ok=True)
        dest_fp = dest_dir / labelled_name

        # Guarantee zero overwrites
        if str(dest_fp) in seen_targets:
            dest_fp = dest_dir / f"{dest_fp.stem}__{stem}.parquet"
        seen_targets.add(str(dest_fp))

        shutil.copy2(fp, dest_fp)
        index_rows.append(
            {
                "Labelled_Filename": dest_fp.name,
                "Category_Folder": cat_folder,
                "Class_Folder": class_folder,
                "Split": split.upper(),
                "Source_Type": source_type,
                "Class_ID": f"C{cid}",
                "Class_Name": cname,
                "Well_Or_Instance_ID": well_id,
                "Timestamp_Tag": ts_tag,
                "Size_KB": round(fp.stat().st_size / 1024.0, 1),
                "Used_In_Model_Role": role,
                "Relative_Path": dest_fp.relative_to(VIEW_DIR).as_posix(),
                "Original_Source_Path": fp.relative_to(ROOT).as_posix(),
            }
        )

    # 05_Processed_ML_Tables
    proc_out = VIEW_DIR / "05_Processed_ML_Tables"
    proc_out.mkdir(parents=True, exist_ok=True)
    shutil.copy2(proc_dir / "window_metadata.parquet", proc_out / "Processed_Window_Metadata_239837_Windows.parquet")
    shutil.copy2(proc_dir / "feature_matrix.parquet", proc_out / "Processed_Feature_Matrix_66_Features.parquet")
    shutil.copy2(proc_dir / "recording_catalog.json", proc_out / "Processed_Recording_Catalog_1119_Real_Recordings.json")
    meta_sample = pd.read_parquet(proc_dir / "window_metadata.parquet").head(500)
    meta_sample.to_csv(proc_out / "Sample_Window_Metadata_First_500_Rows.csv", index=False)

    # 06_Excel_Ready_CSV_Samples (1 real-well CSV per class C0..C9, up to 2000 rows, decoded Event_Name)
    csv_out = VIEW_DIR / "06_Excel_Ready_CSV_Samples"
    csv_out.mkdir(parents=True, exist_ok=True)
    csv_samples_written = 0
    for cid in range(10):
        cands = sorted(sample_candidates[cid], key=lambda x: (x[0], x[1].name))
        if not cands:
            continue
        _, sfp, well_id, split_prefix = cands[0]
        csafe = sanitize_name(class_names[cid])
        df = pd.read_parquet(sfp).head(2000).copy()
        if "timestamp" not in [c.lower() for c in df.columns]:
            df = df.reset_index()
            df = df.rename(columns={df.columns[0]: "timestamp"})
        lbl_col = next((c for c in df.columns if c.lower() in {"class", "label", "target"}), None)
        if lbl_col is not None:
            df.insert(1, "Event_Name", df[lbl_col].map(lambda v: decode_event_label(v, class_names)))
        out_name = f"SAMPLE__Class{cid:02d}_{csafe}__{well_id}__{split_prefix}.csv"
        df.to_csv(csv_out / out_name, index=False)
        csv_samples_written += 1

    # MASTER_DATASET_INDEX.csv
    write_csv(
        VIEW_DIR / "MASTER_DATASET_INDEX.csv",
        list(index_rows[0].keys()),
        index_rows,
    )

    # README_DATASETS.md
    readme = f"""# Labelled Datasets Library — Oil-Well Early-Warning System (3W Dataset v2.0.0)

All raw 3W Dataset 2.0.0 files have been **copied** (never moved or modified) into this separate viewing folder with human-readable labels, organized by **data split/source** and **event class**.

## Folder Structure

| Folder | Contents | File Count | Role in ML Pipeline |
|---|---|---:|---|
| `01_Real_Unseen_Test_Wells/` | Real offshore wells (`WELL-00004`, `00006`, `00010`, `00014`, `00016`, `00026`) | **{counts['test']}** | Completely unseen test holdout (never trained on) |
| `02_Real_Training_Wells/` | Real offshore wells (`34` distinct wells) | **{counts['train']}** | Primary real training set (Stage 1 & Stage 2) |
| `03_Simulated_Physics_Datasets_Aux_Training/` | Physics-simulated fault recordings (`SIMULATED_*`) | **{counts['simulated']}** | Auxiliary Stage-2 rare-class training only |
| `04_Hand_Drawn_Datasets_Aux_Training/` | Expert hand-drawn fault curves (`DRAWN_*`) | **{counts['hand_drawn']}** | Auxiliary Stage-2 rare-class training only |
| `05_Processed_ML_Tables/` | Window metadata, 66-feature matrix, catalog JSON & Excel sample | **4** | Engineered inputs used by LightGBM + XGBoost |
| `06_Excel_Ready_CSV_Samples/` | 1 real-well CSV per class (`C0`–`C9`, 2,000 rows each, decoded `Event_Name`) | **{csv_samples_written}** | Open directly in Microsoft Excel to inspect raw readings |

**Total Raw 3W Dataset Files:** **`{sum(counts.values())}`** (all indexed in `MASTER_DATASET_INDEX.csv`).

## Filename Labelling Convention
- **Real Unseen Test:** `TEST__Class0X_<Event_Name>__<WELL-ID>__<YYYY-MM-DD_HH-MM-SS>.parquet`
- **Real Training:** `TRAIN__Class0X_<Event_Name>__<WELL-ID>__<YYYY-MM-DD_HH-MM-SS>.parquet`
- **Simulated:** `SIMULATED__Class0X_<Event_Name>__<SIMULATED_ID>.parquet`
- **Hand-Drawn:** `HAND_DRAWN__Class0X_<Event_Name>__<DRAWN_ID>.parquet`

## Event Classes (`class` column)
- `0` — Normal Operation
- `1` (`101` transient) — Abrupt Increase of BSW
- `2` (`102` transient) — Spurious Closure of DHSV
- `3` (`103` transient) — Severe Slugging
- `4` (`104` transient) — Flow Instability
- `5` (`105` transient) — Rapid Productivity Loss
- `6` (`106` transient) — Quick Restriction in PCK
- `7` (`107` transient) — Scaling in PCK
- `8` (`108` transient) — Hydrate in Production Line
- `9` (`109` transient) — Hydrate in Service Line

## 11 Core Physical Sensors
- **Pressure (Pa):** `P-PDG`, `P-TPT`, `P-MON-CKP`, `P-JUS-CKGL`, `P-ANULAR`
- **Temperature (degC):** `T-TPT`, `T-PDG`, `T-JUS-CKP`
- **Flow (m3/s):** `QGL`
- **Valve:** `ABER-CKP` (%), `ESTADO-DHSV` (state)
"""
    (VIEW_DIR / "README_DATASETS.md").write_text(readme, encoding="utf-8")
    counts["csv_samples"] = csv_samples_written
    counts["total_raw"] = sum(counts[k] for k in ["test", "train", "simulated", "hand_drawn", "other"])
    print(f"[OK] Built Datasets_For_Viewing/ -> {counts}")
    return counts


def main() -> None:
    cfg = load_config()
    build_accuracy_reports(cfg)
    build_labelled_dataset_library(cfg)


if __name__ == "__main__":
    main()
