# Automated Validation Report
## Explainable Machine Learning-Based Early Detection and Severity Assessment of Abnormal Events in Oil Wells

**Generated (UTC):** `2026-11-21T15:53:10.380472+00:00`  
**Primary ML Model:** `XGBoost (Extreme Gradient Boosting)` — Single Primary Classifier  
**Disclaimer:** `Model-Derived Risk Index — Not an Operational Safety Threshold.`

---

## 1. Dataset Overview
- **Dataset:** 3W Dataset v2.0.0
- **Official Sources:** UCI (`https://archive.ics.uci.edu/dataset/540/3w+dataset`), Petrobras GitHub (`https://github.com/petrobras/3W`), Figshare DOI (`https://doi.org/10.6084/m9.figshare.29205836`)
- **Real-Only Policy:** `True` (raw file counts by source: `{'REAL': 1119, 'SIMULATED': 1089, 'HAND_DRAWN': 20, 'OTHER': 0}`)
- **Inspected Real Recordings:** 1119 across **40 distinct oil wells**
- **Total Raw Observations:** 32,872,250
- **Median Sampling Interval:** 1.0 s
- **Total Recording Duration:** 9130.87 hours
- **Available Sensor Variables (27):** `ABER-CKGL, ABER-CKP, ESTADO-DHSV, ESTADO-M1, ESTADO-M2, ESTADO-PXO, ESTADO-SDV-GL, ESTADO-SDV-P, ESTADO-W1, ESTADO-W2, ESTADO-XO, P-ANULAR, P-JUS-BS, P-JUS-CKGL, P-JUS-CKP, P-MON-CKGL, P-MON-CKP, P-MON-SDV-P, P-PDG, P-TPT, PT-P, QBS, QGL, T-JUS-CKP, T-MON-CKP, T-PDG, T-TPT`

### Retained Event Classes (Mapped Transient 100+k → k for Early Detection)
| Class ID | Event Name | Distinct Wells |
|---:|---|---:|
| 0 | Normal Operation | 40 |
| 1 | Abrupt Increase of BSW | 3 |
| 2 | Spurious Closure of DHSV | 7 |
| 3 | Severe Slugging | 2 |
| 4 | Flow Instability | 7 |
| 5 | Rapid Productivity Loss | 3 |
| 6 | Quick Restriction in PCK | 2 |
| 7 | Scaling in PCK | 6 |
| 8 | Hydrate in Production Line | 9 |
| 9 | Hydrate in Service Line | 7 |

---

## 2. Data Validation, Preprocessing & Well-Wise Splitting
- **Raw rows validated:** 32,872,250 → **Clean rows retained:** 28,843,850
- **Dropped invalid timestamps:** 0 | **Duplicate timestamps removed:** 0 | **Dropped missing labels:** 4,028,400 | **Infinite values replaced:** 0
- **Missing-value strategy:** Drop sensors with > 70% missingness → causal per-recording forward-fill (limit 60 samples) → well-invariant causal initial-baseline normalization for continuous sensors (`P-*`, `T-*`, `Q*`) + native XGBoost `NaN` split routing for unequipped sensors (zero test leakage).
- **Selected Sensors (19):** `ABER-CKP, ESTADO-DHSV, ESTADO-M1, ESTADO-M2, ESTADO-PXO, ESTADO-SDV-GL, ESTADO-SDV-P, ESTADO-W1, ESTADO-W2, ESTADO-XO, P-ANULAR, P-JUS-CKGL, P-MON-CKP, P-PDG, P-TPT, QGL, T-JUS-CKP, T-PDG, T-TPT`
- **Dropped Sensors:** `{'ABER-CKGL': 0.741681, 'P-JUS-BS': 1.0, 'P-JUS-CKP': 0.895082, 'P-MON-CKGL': 0.990608, 'P-MON-SDV-P': 1.0, 'PT-P': 1.0, 'QBS': 1.0, 'T-MON-CKP': 0.8494}`
- **Windowing:** `WINDOW_SIZE = 60s`, `STEP_SIZE = 10s`, causal label strategy = `last_valid`
- **Extracted Features:** 342 causal statistical, temporal, and baseline-deviation features

### Strictly Disjoint Well-Wise Splits (Zero Well Overlap)
| Split | Wells | Recordings | Windows | Well IDs |
|---|---:|---:|---:|---|
| Train | 25 | 613 | 157,756 | `WELL-00001, WELL-00002, WELL-00007, WELL-00008, WELL-00009, WELL-00011, WELL-00012, WELL-00019, WELL-00020, WELL-00021, WELL-00022, WELL-00025, WELL-00028, WELL-00029, WELL-00031, WELL-00032, WELL-00033, WELL-00034, WELL-00035, WELL-00036, WELL-00037, WELL-00038, WELL-00039, WELL-00041, WELL-00042` |
| Validation | 8 | 235 | 66,622 | `WELL-00003, WELL-00004, WELL-00005, WELL-00016, WELL-00024, WELL-00027, WELL-00030, WELL-00040` |
| **Unseen Test** | **7** | **271** | **82,220** | `WELL-00006, WELL-00010, WELL-00013, WELL-00014, WELL-00015, WELL-00023, WELL-00026` |

---

## 3. XGBoost Model Progression (Single Primary Classifier)
Selected tuned XGBoost configuration 'xgb_depth5_lr005_reg' based on highest validation Macro F1 (0.3440 vs baseline 0.3278) with tempered class weighting and early stopping at 44 boosting rounds, then refit on Train+Val wells while keeping Test wells completely unseen.

| Stage | Val Macro F1 | Unseen Test Accuracy | Unseen Test Macro F1 | Unseen Test Weighted F1 | Unseen Test Macro PR-AUC | Unseen Test FPR | Unseen Test FNR |
|---|---:|---:|---:|---:|---:|---:|---:|
| Baseline XGBoost | 0.3278 | 0.2929 | 0.1487 | 0.1376 | 0.2318 | 0.0109 | 0.9698 |
| Tuned XGBoost (Val-Selected) | 0.3440 | 0.2778 | 0.1779 | 0.1530 | 0.2115 | 0.1014 | 0.7191 |
| Final Deployed XGBoost | Refit on Train+Val | 0.2962 | 0.2193 | 0.1441 | 0.3565 | 0.0145 | 0.9395 |

### Final XGBoost Hyperparameters
```json
{
  "n_estimators": 100,
  "max_depth": 5,
  "learning_rate": 0.05,
  "subsample": 0.75,
  "colsample_bytree": 0.5,
  "min_child_weight": 25,
  "reg_alpha": 2.0,
  "reg_lambda": 6.0
}
```

---

## 4. Unseen-Well Classification Performance (Final XGBoost)
- **Accuracy:** 0.2962
- **Macro Precision / Recall / F1:** 0.3021 / 0.2875 / **0.2193**
- **Weighted Precision / Recall / F1:** 0.2015 / 0.2962 / **0.1441**
- **Macro PR-AUC:** 0.3565 | **Abnormal-vs-Normal PR-AUC:** 0.7759
- **False-Positive Rate (False-Alarm Rate):** 0.0145
- **False-Negative Rate (Missed-Event Rate):** 0.9395

### Per-Class Unseen Test Performance
| Class ID | Event Name | Support | Precision | Recall | F1-Score | PR-AUC |
|---:|---|---:|---:|---:|---:|---:|
| 0 | Normal Operation | 23853 | 0.3001 | 0.9855 | 0.4601 | 0.2660 |
| 1 | Abrupt Increase of BSW | 534 | 0.0000 | 0.0000 | 0.0000 | 0.0036 |
| 2 | Spurious Closure of DHSV | 534 | 0.3385 | 0.4906 | 0.4006 | 0.4986 |
| 3 | Severe Slugging | 12400 | 0.0000 | 0.0000 | 0.0000 | 0.8111 |
| 4 | Flow Instability | 41600 | 0.1808 | 0.0008 | 0.0015 | 0.3497 |
| 5 | Rapid Productivity Loss | 267 | 0.9204 | 0.6929 | 0.7906 | 0.6362 |
| 6 | Quick Restriction in PCK | 0 | 0.0000 | 0.0000 | 0.0000 | N/A |
| 7 | Scaling in PCK | 1602 | 0.8622 | 0.1055 | 0.1880 | 0.1673 |
| 8 | Hydrate in Production Line | 801 | 0.0380 | 0.0037 | 0.0068 | 0.3249 |
| 9 | Hydrate in Service Line | 629 | 0.0791 | 0.3084 | 0.1259 | 0.1509 |

---

## 5. Early-Warning & Detection Lead-Time Validation
*(Distinct from window-level classification metrics — evaluates consecutive-window warning reliability on unseen test recordings)*

- **Unseen Test Event Recordings:** 152 (Normal-only recordings: 119)
- **Events Detected Early (before steady-state onset):** 4
- **Events Detected Late (after steady-state onset):** 0
- **Events Detected (Lead Time Unavailable due to dataset label structure):** 26
- **Missed Events:** 122 (Overall event detection rate: 19.7%)
- **False Warnings on Normal-Only Recordings:** 0 / 119 (0.0%)
- **Measurable Lead-Time Events (Test Split):** 4 (Positive early-warning lead times: 4)
- **Positive Early-Warning Lead Time (Test):** Mean = `24720.0s` (412.0 min), Median = `8049.0s` (134.15 min), Min/Max = `2596.0s` / `80186.0s`
- **All Measurable Lead Times across Full Cross-Well Evaluation:** Count = 14, Positive Early Mean = `60630.0s` (1010.5 min), Median = `4777.0s`

---

## 6. Cross-Well Generalization Analysis
- **Protocol:** 5-Fold GroupKFold strictly grouped by `well_id` across all **40 distinct wells** (fresh preprocessor + XGBoost per fold).
- **Cross-Well Out-of-Fold Accuracy:** 0.4024
- **Cross-Well Out-of-Fold Macro F1:** 0.2195
- **Cross-Well Out-of-Fold Weighted F1:** 0.2880
- **Cross-Well Abnormal Recall / FPR:** 0.3134 / 0.1213
- **Generalization Gap (Train+Val Macro F1 − Unseen Test Macro F1):** `+0.6335`
- **Generalization Gap (Train+Val Macro F1 − Cross-Well OOF Macro F1):** `+0.6333`

> **Honest Generalization Assessment:** Well-to-well operational heterogeneity (different reservoir pressures, choke geometries, gas-lift configurations, and sensor availability) produces a measurable cross-well generalization gap compared to training performance. Because unseen wells can exhibit baseline operating ranges unseen during training, causal rolling-baseline deviation features help generalization, while rare fault classes present in very few wells remain challenging.

---

## 7. Global SHAP Explainability (Sensor-Level Contributions)
*SHAP values quantify contribution to XGBoost predictions, not physical causality.*

| Rank | Sensor Variable | Mean |SHAP| | Relative Share (%) | Top Driving Feature |
|---:|---|---:|---:|---|
| 1 | `P-JUS-CKGL` | 0.65926 | 21.98% | `P-JUS-CKGL__std` |
| 2 | `T-TPT` | 0.32921 | 10.98% | `T-TPT__pct_change` |
| 3 | `QGL` | 0.32811 | 10.94% | `QGL__last` |
| 4 | `P-TPT` | 0.32223 | 10.74% | `P-TPT__last` |
| 5 | `P-ANULAR` | 0.23572 | 7.86% | `P-ANULAR__min` |
| 6 | `T-JUS-CKP` | 0.22906 | 7.64% | `T-JUS-CKP__std` |
| 7 | `T-PDG` | 0.16959 | 5.65% | `T-PDG__dev_from_baseline` |
| 8 | `ESTADO-DHSV` | 0.14530 | 4.84% | `ESTADO-DHSV__mean` |

---

## 8. Model-Derived Severity / Risk Score Summary
- **Disclaimer:** Model-Derived Risk Index — Not an Operational Safety Threshold.
- **Unseen Test Mean / Median Risk Score (True Normal):** 18.83 / 15.5
- **Unseen Test Mean / Median Risk Score (True Abnormal):** 35.15 / 21.5
- **Category Distribution (Unseen Test Windows):** `{'Low': 52329, 'Moderate': 12960, 'High': 6151, 'Critical': 10780}`

---

## 9. Error Analysis Summary (Unseen Test Wells)
- **Correct Abnormal Detections:** 845
- **False Alarms (Normal flagged as Abnormal):** 346
- **Missed Events (Abnormal flagged as Normal):** 54,833
- **Low-Confidence Predictions (< 60%):** 19,370

---

## 10. Scientific Limitations
1. **Dataset Limitations:** Real offshore wells in 3W Dataset 2.0.0 have uneven sensor availability, strong class imbalance, and a limited number of distinct wells per fault type. Simulated and hand-drawn instances were intentionally excluded from training so the model learns strictly from genuine field observations.
2. **Lead-Time Limitations:** Detection lead time can only be calculated scientifically when a recording captures both a pre-event baseline and a labeled steady-state event onset (`1..9`). Recordings that begin already in fault or remain transient-only (`100+k`) are explicitly reported as lead-time unavailable rather than fabricated.
3. **Cross-Well Generalization Limitations:** Distinct offshore wells differ substantially in pressure, temperature, fluid composition, and sensor calibration; therefore unseen-well accuracy is lower than within-well performance and must be monitored carefully.
4. **Explainability Limitations:** SHAP values explain how input sensor features influence XGBoost log-odds outputs; they do **not** prove physical root-cause or reservoir causality.
5. **Risk Index Limitations:** The 0–100 risk score is a transparent **model-derived decision-support index**, NOT an industrial safety limit, regulatory threshold, or operational control certification.