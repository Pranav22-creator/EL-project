# Evaluation Report — Explainable Oil-Well Early-Warning System

**Generated (UTC):** `2026-12-19T09:59:43.850995+00:00`  
**ML Algorithm:** `Two-Stage Hierarchical LightGBM + XGBoost`  
**Disclaimer:** `Model-Derived Research Indicator - Not an Industrial Safety Threshold.`

## 1. Dataset Summary
- **Dataset:** 3W Dataset v2.0.0 (real offshore oil wells only)
- **Distinct Oil Wells Used:** 40 (1119 recordings, 32,872,250 raw 1-second readings)
- **Core Sensors Used (11):** `P-PDG, P-TPT, P-MON-CKP, P-JUS-CKGL, P-ANULAR, T-TPT, T-PDG, T-JUS-CKP, QGL, ABER-CKP, ESTADO-DHSV`
- **Features Extracted:** 66 (6 simple statistical features per sensor: `mean_shift, std, min_shift, max_shift, change, deviation`)
- **Training Set:** 34 wells · 161,250 windows
- **Unseen Test Set:** 6 completely unseen wells · 78,587 windows

## 2. Unseen Test Well Performance
- **Accuracy:** 61.30%
- **Precision (Macro):** 16.85%
- **Recall (Macro):** 21.55%
- **Macro F1-Score:** 16.14% | **Weighted F1-Score:** 63.80%
- **False-Alarm Rate (Normal flagged as Abnormal):** 14.74%
- **Missed-Event Rate (Abnormal flagged as Normal):** 17.78%

## 3. Cross-Well Validation (5-Fold Across All 40 Real Wells)
- **Cross-Well Accuracy:** 36.38%
- **Cross-Well Macro F1:** 22.33% | **Weighted F1:** 33.85%
- **Cross-Well False-Alarm Rate:** 28.45%

## 4. Early-Warning & Detection Lead-Time Results (Unseen Test Recordings)
- **Abnormal Event Recordings Tested:** 197 (Normal-only recordings: 132)
- **Detected Early (Before Steady-State Onset):** 7
- **Detected (Late or No Steady-State Onset Label):** 155
- **Missed Events:** 35
- **False Critical Warnings on Normal Recordings:** 14 / 132 (10.6%)
- **Measurable Early Lead Time (n=7):** Mean = `33.45 min`, Median = `34.55 min`, Min/Max = `188.0s` / `3725.0s`

## 5. Most Influential Sensors (Global SHAP)
| Rank | Sensor | Group | Share of Influence (%) |
|---:|---|---|---:|
| 1 | Gas-Lift Valve Pressure (P-JUS-CKGL) | Pressure | 16.5% |
| 2 | Tubing Temperature (T-TPT) | Temperature | 15.6% |
| 3 | Tubing Pressure (P-TPT) | Pressure | 11.8% |
| 4 | Choke Downstream Temperature (T-JUS-CKP) | Temperature | 9.8% |
| 5 | Choke Upstream Pressure (P-MON-CKP) | Pressure | 9.8% |
| 6 | Annulus Pressure (P-ANULAR) | Pressure | 9.7% |

## 6. Key Limitations
- Real offshore wells differ in baseline pressure, temperature, and installed sensors, making unseen-well generalization inherently harder than testing on the same well.
- Several 3W event classes only appear in 2-3 real wells, limiting cross-well recall for rare faults.
- Detection lead time is calculated strictly when a recording contains both a pre-event baseline and a labeled steady-state onset; it is never guessed.
- SHAP reflects model contribution, not physical causality, and the 0-100 Risk Score is a research indicator rather than an industrial safety threshold.