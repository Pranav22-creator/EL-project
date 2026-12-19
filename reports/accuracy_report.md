# Comprehensive Accuracy Report — Oil-Well Early-Warning System

**Generated (UTC):** `2026-12-19T11:09:37.526657+00:00`  
**Evaluation Artifact Timestamp (UTC):** `2026-12-19T09:59:43.850995+00:00`  
**ML Algorithm:** `Two-Stage Hierarchical LightGBM + XGBoost` (LightGBM `4.6.0` + XGBoost `3.3.0`)  
**Dataset:** 3W Dataset v2.0.0 (`40` real wells, `1119` real recordings, `32,872,250` raw 1 Hz rows)  
**Stage-2 Training Augmentation:** `19,738` auxiliary `SIMULATED_*` / `DRAWN_*` abnormal windows (strictly training-only, never in test or CV folds)  
**Disclaimer:** `Model-Derived Research Indicator - Not an Industrial Safety Threshold.`

---

## 1. Executive Summary (Before vs. After Model Upgrade)

Evaluated strictly on **6 completely unseen real offshore wells** (`78,587` windows, **0 well overlap** with the `34` training wells / `161,250` windows):

| Metric | Old v2.0.0 Single XGBoost | New v2.1.0 Hierarchical LGB+XGB | Change |
|---|---:|---:|---:|
| Unseen 10-Class Accuracy (%) | 28.05 | **61.30** | +33.25 pts |
| Unseen Weighted F1 (%) | 17.74 | **63.80** | +46.06 pts |
| Unseen Macro F1 (%) | 10.18 | **16.14** | +5.96 pts |
| Unseen Macro Precision (%) | N/A | **16.85** | - |
| Unseen Macro Recall (%) | N/A | **21.55** | - |
| Abnormal Detection Recall (%) | 42.55 | **82.22** | +39.67 pts |
| Missed-Event Rate FNR (%) | 57.45 | **17.78** | -39.67 pts |
| Normal False-Alarm Rate FPR (%) | 3.50 | **14.74** | +11.24 pts |
| Binary Abnormal ROC-AUC | 0.9051 | **0.8872** | -0.0179 |
| Binary Abnormal PR-AUC | 0.9511 | **0.9271** | -0.0240 |
| Early-Warning Recordings Detected | 139 / 197 (70.6%) | **162 / 197 (82.2%)** | +23 caught |
| Early Detections w/ Measurable Lead Time | 4 | **7 (median 34.55 min)** | +3 early |
| 5-Fold Cross-Well Accuracy (%) | 38.72 | **36.38** | -2.34 pts |
| 5-Fold Cross-Well Macro F1 (%) | 19.75 | **22.33** | +2.58 pts |

---

## 2. Per-Unseen-Well Holdout Accuracy Breakdown

| Well ID | Recordings | Windows | Old Acc (%) | New Acc (%) | Change | Weighted F1 (%) | Binary ROC-AUC | Binary PR-AUC | Recall @ 0.45 | Normal FPR @ 0.45 | True Classes |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `WELL-00004` | 58 | 15,431 | 19.43% | **81.88%** | +62.45 | 80.19% | 0.7276 | 0.9160 | 98.8% | 85.1% | `C0, C4, C6` |
| `WELL-00006` | 117 | 18,150 | 95.26% | **94.75%** | -0.51 | 93.13% | 0.5947 | 0.0737 | 2.5% | 0.9% | `C0, C1, C7` |
| `WELL-00010` | 89 | 25,950 | 1.19% | **65.34%** | +64.15 | 76.79% | 0.5178 | 0.9550 | 90.6% | 81.6% | `C0, C2, C4` |
| `WELL-00014` | 55 | 16,500 | 2.47% | **3.92%** | +1.45 | 0.53% | 0.6423 | 0.9877 | 64.7% | 52.3% | `C0, C3, C4, C9` |
| `WELL-00016` | 7 | 1,656 | 41.12% | **26.69%** | -14.43 | 22.67% | 0.6590 | 0.7751 | 48.5% | 32.9% | `C0, C5, C9` |
| `WELL-00026` | 3 | 900 | 39.67% | **33.33%** | -6.34 | 16.74% | 0.7489 | 0.8704 | 0.8% | 0.0% | `C0, C8` |

---

## 3. Per-Class Performance (Unseen Test Wells, `n = 78,587`)

| Class | Event Name | Support | Precision | Recall | F1-Score | ROC-AUC | PR-AUC |
|---|---|---:|---:|---:|---:|---:|---:|
| **C0** | Normal Operation | 21,815 | 0.6482 | 0.8526 | **0.7365** | 0.8872 | 0.8244 |
| **C1** | Abrupt Increase of BSW | 400 | 0.0000 | 0.0000 | **0.0000** | 0.1262 | 0.0028 |
| **C2** | Spurious Closure of DHSV | 200 | 0.0000 | 0.0000 | **0.0000** | 0.9453 | 0.0239 |
| **C3** | Severe Slugging | 9,300 | 0.0000 | 0.0000 | **0.0000** | 0.6169 | 0.1357 |
| **C4** | Flow Instability | 44,100 | 0.9267 | 0.6599 | **0.7709** | 0.7922 | 0.8285 |
| **C5** | Rapid Productivity Loss | 779 | 0.0750 | 0.0270 | **0.0397** | 0.8016 | 0.0516 |
| **C6** | Quick Restriction in PCK | 248 | 0.0000 | 0.0000 | **0.0000** | 0.3557 | 0.0022 |
| **C7** | Scaling in PCK | 400 | 0.0023 | 0.0200 | **0.0042** | 0.4770 | 0.0044 |
| **C8** | Hydrate in Production Line | 600 | 0.0000 | 0.0000 | **0.0000** | 0.8117 | 0.0185 |
| **C9** | Hydrate in Service Line | 745 | 0.0332 | 0.5960 | **0.0629** | 0.8422 | 0.0469 |

---

## 4. 10×10 Confusion Matrix (Actual Rows × Predicted Columns)

| Actual \ Pred | C0 | C1 | C2 | C3 | C4 | C5 | C6 | C7 | C8 | C9 | Total |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **C0** Normal Operation | 18,600 | 0 | 1 | 0 | 2,275 | 1 | 0 | 288 | 147 | 503 | **21,815** |
| **C1** Abrupt Increase of B | 398 | 0 | 0 | 0 | 2 | 0 | 0 | 0 | 0 | 0 | **400** |
| **C2** Spurious Closure of  | 32 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 13 | 155 | **200** |
| **C3** Severe Slugging | 3,145 | 0 | 0 | 0 | 14 | 258 | 0 | 0 | 431 | 5,452 | **9,300** |
| **C4** Flow Instability | 4,899 | 0 | 0 | 0 | 29,103 | 0 | 0 | 2,962 | 425 | 6,711 | **44,100** |
| **C5** Rapid Productivity L | 280 | 0 | 2 | 0 | 0 | 21 | 0 | 6 | 359 | 111 | **779** |
| **C6** Quick Restriction in | 64 | 0 | 0 | 0 | 1 | 0 | 0 | 183 | 0 | 0 | **248** |
| **C7** Scaling in PCK | 382 | 0 | 0 | 0 | 10 | 0 | 0 | 8 | 0 | 0 | **400** |
| **C8** Hydrate in Productio | 595 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 5 | **600** |
| **C9** Hydrate in Service L | 301 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 444 | **745** |

---

## 5. 5-Fold Cross-Well Validation (All 40 Real Offshore Wells)

| Fold | Test Wells | Test Windows | Accuracy (%) | Macro F1 (%) | Weighted F1 (%) | False-Alarm Rate (%) |
|---:|---:|---:|---:|---:|---:|---:|
| Fold 1 | 1 | 66,450 | 40.74% | 21.76% | 32.39% | 22.88% |
| Fold 2 | 10 | 43,200 | 22.57% | 38.89% | 18.53% | 17.26% |
| Fold 3 | 10 | 43,356 | 46.78% | 26.01% | 51.95% | 40.59% |
| Fold 4 | 9 | 43,481 | 24.11% | 23.05% | 29.45% | 51.42% |
| Fold 5 | 10 | 43,350 | 45.37% | 19.80% | 38.68% | 6.72% |
| **Overall OOF** | **40** | **239,837** | **36.38%** | **22.33%** | **33.85%** | **28.45%** |

---

## 6. Recording-Level Early-Warning & Lead-Time Summary

| Metric | Value |
|---|---:|
| Total Unseen Recordings Evaluated | **329** |
| Abnormal Event Recordings | **197** |
| Normal-Only Recordings | **132** |
| Detected Early (Before Steady-State Onset) | **7** |
| Detected Late | **0** |
| Detected (No Eligible Pre-Event Baseline/Onset) | **155** |
| Total Abnormal Recordings Detected | **162** |
| Missed Abnormal Recordings | **35** |
| Normal-Only False Critical Warnings | **14** |
| Normal-Only Recording False-Alarm Rate (%) | **10.61** |
| Measurable Lead-Time Count (n) | **7** |
| Lead-Time Mean (minutes) | **33.45** |
| Lead-Time Median (minutes) | **34.55** |
| Lead-Time Min (seconds) | **188.0** |
| Lead-Time Max (seconds) | **3725.0** |

---

## 7. Global TreeSHAP Sensor Importance

Computed on `1,200` unseen test windows (average of normalized Stage-1 & Stage-2 XGBoost SHAP importances):

| Rank | Sensor | Group | Share of Influence (%) |
|---:|---|---|---:|
| 1 | Gas-Lift Valve Pressure (P-JUS-CKGL) | Pressure | **16.5%** |
| 2 | Tubing Temperature (T-TPT) | Temperature | **15.6%** |
| 3 | Tubing Pressure (P-TPT) | Pressure | **11.8%** |
| 4 | Choke Downstream Temperature (T-JUS-CKP) | Temperature | **9.8%** |
| 5 | Choke Upstream Pressure (P-MON-CKP) | Pressure | **9.8%** |
| 6 | Annulus Pressure (P-ANULAR) | Pressure | **9.7%** |
| 7 | Bottomhole Temperature (T-PDG) | Temperature | **7.3%** |
| 8 | Production Choke Opening (ABER-CKP) | Valve | **7.0%** |
| 9 | Gas-Lift Flow Rate (QGL) | Flow | **6.1%** |
| 10 | Bottomhole Pressure (P-PDG) | Pressure | **4.0%** |
| 11 | Safety Valve State (DHSV) (ESTADO-DHSV) | Valve | **2.2%** |

---

## 8. Visual Figures & Excel-Ready CSV Tables

### Figures
![Confusion Matrix](figures/confusion_matrix.png)

![Cross-Well Accuracy](figures/cross_well_accuracy.png)

![Global SHAP Importance](figures/global_shap.png)

### Excel-Ready Metric CSV Tables (`reports/accuracy_tables/`)
- `overall_summary.csv` — Before-vs-after headline metrics
- `per_unseen_well_accuracy.csv` — Breakdown across all 6 unseen test wells
- `per_class_metrics.csv` — Precision, Recall, F1, ROC-AUC, PR-AUC for C0–C9
- `confusion_matrix_10x10.csv` — Full 10×10 confusion matrix
- `cross_well_40_wells.csv` — 5-fold CV accuracy for all 40 real wells
- `early_warning_summary.csv` — Recording-level early-warning & lead-time stats

---

## 9. Key Scientific Limitations
- **Rare-class scarcity across real wells:** Several abnormal classes (`C1`, `C3`, `C6`) only exist in 1–2 real training wells, which limits exact multiclass fault naming on unseen wells such as `WELL-00014` (`C3 Severe Slugging`).
- **Heterogeneous instrumentation:** Different offshore wells install different subsets of the 11 core sensors; NaN-preserving random sensor-dropout augmentation substantially mitigated the `WELL-00010` collapse (`1.19% → 65.34%`).
- **False-alarm tradeoff:** Raising abnormal recall from `42.55%` to `82.22%` increased the window-level normal false-alarm rate from `3.50%` to `14.74%` (`10.6%` at the recording level).
- **SHAP & Risk Disclaimer:** SHAP reflects model feature contribution, not proven physical causality. `Model-Derived Research Indicator - Not an Industrial Safety Threshold.`