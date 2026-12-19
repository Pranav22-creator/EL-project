# Project Handover Document

**Project Title:** Explainable Machine Learning-Based Early Detection and Severity Assessment of Abnormal Events in Oil Wells  
**Repository:** `https://github.com/Pranav22-creator/EL-project.git` (branch: `main`)  
**Handover Date:** 2026-12-19  
**Application Version:** `2.0.0` (Simplified, Bug-Audited, Regression-Verified & Frozen)  
**Model Artifact Timestamp (UTC):** `2026-12-19T05:12:15.468854+00:00`

> **Mandatory Scientific Disclaimer:** `Model-Derived Research Indicator - Not an Industrial Safety Threshold.`  
> SHAP attributions reflect XGBoost model feature contributions, not proven physical causality in an oil well.

---

## 1. Executive Summary & Current State

This project implements a reproducible, end-to-end early-warning and severity-assessment decision-support system for offshore oil wells using the real **Petrobras 3W Oil-Well Dataset (v2.0.0)**, a single **XGBoost Classifier** (no competing ML models), **TreeSHAP** sensor-level explainability, a **FastAPI** backend, and a **4-page React + TypeScript** industrial monitoring dashboard.

### Current Lifecycle Status
- **Architecture:** Redesigned and simplified for viva clarity, maintainability, and zero unnecessary complexity (6 ML modules, 2 backend files with 6 API endpoints, 4 frontend dashboard pages).
- **Bug Audit & Regression Testing:** Completed an independent full-stack audit (**13 bugs found and fixed** across ML, backend, and frontend), followed by a full freeze and final regression pass (**pipeline passed, 6/6 automated acceptance tests passed, TypeScript/Vite production build passed, live proxied API checks passed**).
- **Scientific Diagnostic Audit:** Completed a strictly read-only audit of the frozen XGBoost model (`models/xgboost_model/final_model.json`) confirming **zero pipeline/leakage bugs**, strong **binary abnormal detection (`0.9077` ROC-AUC / `0.9508` PR-AUC)** and **0–100 Risk Score separation (`0.9312` ROC-AUC)**, mathematically exact **TreeSHAP additivity (`max diff = 1e-6`)**, and documenting the verified root causes behind the low 10-class unseen-well accuracy (`29.06%`).
- **Freeze Status:** All ML code, hyperparameters, datasets, saved models, evaluation reports, backend routes, and frontend views remain **frozen as verified**. Only this `HANDOVER.md` file was added for repository handover.

> **Documentation Sync Note:** `README.md` Section 3 still displays pre-bug-audit snapshot numbers (`27.60%` test accuracy / `35.87%` cross-well accuracy) from prior to the BUG-03/BUG-06 fixes and final frozen run. The authoritative frozen evaluation figures live in `reports/metrics/evaluation_summary.json`, `reports/validation_report/validation_report.md`, `models/model_metadata/model_metadata.json`, the live **Model Performance** dashboard page, and Section 5 of this handover document.

---

## 2. Non-Negotiable Project Constraints

Any future contributor continuing this repository must preserve these standing constraints unless explicitly changed by the project owner:

1. **Single Primary ML Model Only:** Use **only `XGBoost Classifier`** (`xgboost`). Do **not** introduce Random Forest, SVM, Isolation Forest, One-Class SVM, Autoencoder, LSTM, GRU, 1D-CNN, or other competing classifiers. SHAP (`shap.TreeExplainer`) is required for explainability and is not a competing model.
2. **Real Data Only:** Use only real offshore well recordings (`WELL-*`) from official **3W Dataset 2.0.0**. Never modify `data/raw/`, never train on simulated (`SIMULATED_*`) or hand-drawn (`DRAWN_*`) recordings, and never fabricate sensor readings, metrics, lead times, or SHAP explanations.
3. **Strict Causality & Well-Wise Separation:** Every window feature uses only observations at or before `window_end`. Train/test and cross-well splits are strictly well-wise (zero well overlap).
4. **No Startup Retraining:** The FastAPI backend loads the saved model (`models/xgboost_model/final_model.json`) once at startup; it must never retrain when the web app launches.
5. **Scientific Honesty:** Always distinguish verified results from limitations; never claim operational safety certification, guaranteed failure prediction, or physical causality from SHAP.

---

## 3. Repository Structure & Component Inventory

```text
EL 1/
├── HANDOVER.md                             # This complete technical & scientific handover
├── README.md                               # Viva-friendly architecture & component overview
├── RUN_INSTRUCTIONS.md                     # Quick-start commands for local execution
├── config.yaml                             # Single source of truth for sensors, thresholds & hyperparameters
├── run_pipeline.py                         # Full reproducible ML pipeline entry point
├── requirements.txt                        # Python dependencies
├── pytest.ini                              # Pytest configuration
├── .gitignore                              # Excludes raw 3W binaries, parquet matrices, node_modules, caches
│
├── data/
│   ├── raw/
│   │   ├── acquisition_metadata.json       # Tracked: DOI, Figshare URL, MD5, version 2.0.0 provenance
│   │   ├── 3w_dataset_2.0.0.zip            # Ignored (1.79 GB) — auto-downloaded by run_pipeline.py
│   │   └── 3w_dataset_2.0.0/               # Ignored (2,228 parquet files) — extracted unmodified
│   └── processed/
│       ├── recording_catalog.json          # Tracked (835 KB): index of 1,119 real recordings & splits
│       ├── feature_matrix.parquet          # Ignored (31.9 MB) — regenerated by run_pipeline.py
│       └── window_metadata.parquet         # Ignored (2.5 MB) — regenerated by run_pipeline.py
│
├── ml/                                     # 6 modular ML files
│   ├── dataset.py                          # Figshare acquisition, real-only loading, causal ffill, 60s/10s windowing
│   ├── features.py                         # 6 causal statistical features × 11 sensors = 66 features
│   ├── warning_and_risk.py                 # 3-state Early Warning, 0-100 Risk Score, strict Lead Time
│   ├── explain.py                          # TreeSHAP top-3 sensors, top-6 features, plain-English summary
│   ├── train_and_evaluate.py               # Single XGBoost training, holdout eval, 5-fold CV, plots & report
│   └── inference.py                        # Thread-safe model loader, real recording replay & LRU cache
│
├── models/                                 # Frozen trained artifacts (tracked in git)
│   ├── xgboost_model/final_model.json      # Trained 10-class XGBoost model (2.15 MB)
│   ├── preprocessing_pipeline/
│   │   ├── feature_config.json             # Exact 66-feature list, sensor map & labels
│   │   └── label_encoder.joblib            # Fitted sklearn LabelEncoder ([0..9])
│   └── model_metadata/model_metadata.json  # Training timestamp, well splits & summary metrics
│
├── reports/                                # Frozen evaluation outputs (tracked in git)
│   ├── metrics/evaluation_summary.json     # Complete unseen-test, cross-well, early-warning & global SHAP JSON
│   ├── validation_report/validation_report.md
│   └── figures/
│       ├── confusion_matrix.png
│       ├── cross_well_accuracy.png
│       └── global_shap.png
│
├── backend/                                # 2 clean FastAPI files
│   ├── service.py                          # MonitoringService singleton (loads saved model & catalog once)
│   └── main.py                             # FastAPI app, CORS, static /api/figures, 6 REST routes
│
├── frontend/                               # React 18 + TypeScript + Tailwind + Recharts + Vite 6
│   ├── package.json / vite.config.ts       # Dev server on 127.0.0.1:5173 with /api proxy -> 127.0.0.1:8000
│   └── src/
│       ├── App.tsx                         # 4-page shell, replay timer, clamped windowIdx, auto-rewind
│       ├── types/api.ts                    # Strict TypeScript interfaces matching backend responses
│       ├── services/api.ts                 # Typed fetch client for all 6 endpoints
│       ├── components/
│       │   ├── ReplayBar.tsx               # Well/Recording selectors, Play/Pause/Reset, Speed, Timeline seek
│       │   ├── RiskCard.tsx                # 0-100 Risk Score card + continuous category thresholds + disclaimer
│       │   ├── StatusBadge.tsx             # NORMAL / WARNING / CRITICAL status badges
│       │   └── ConfusionMatrix.tsx         # Interactive 10×10 confusion matrix table
│       └── pages/
│           ├── OverviewPage.tsx            # Page 1: KPI summary, 3 key sensors (with fallback), recent alerts
│           ├── SensorMonitoringPage.tsx    # Page 2: Grouped Pressure/Temp/Flow/Valve sensor trends (HH:MM:SS)
│           ├── DetectionExplainPage.tsx    # Page 3: Event probabilities, EW timeline, Risk, Top-3 SHAP & summary
│           └── ModelPerformancePage.tsx    # Page 4: Dataset stats, holdout, per-class, confusion matrix, CV, EW
│
└── tests/
    └── test_acceptance.py                  # 6 automated end-to-end acceptance & regression tests
```

### FastAPI Endpoints (`backend/main.py`)
| Method | Route | Purpose |
|---|---|---|
| `GET` | `/api/health` | Service status, model loaded flag, well/recording counts, dataset version |
| `GET` | `/api/wells` | All 40 real wells with split tag (`train`/`test`), recording counts, and classes |
| `GET` | `/api/recordings?well_id=...` | List recordings (filtered by well; returns `404` for unknown `well_id`) |
| `GET` | `/api/replay/{recording_id}` | Runs real causal preprocessing, feature extraction, XGBoost inference, EW & Risk on raw 3W parquet (`max_replay_windows: 500`) |
| `GET` | `/api/replay/{recording_id}/explain/{window_idx}` | Computes on-demand local TreeSHAP explanation for `window_idx >= 0` (`422` if `< 0`, `400` if out of bounds, `404` if recording missing) |
| `GET` | `/api/performance` | Serves frozen `reports/metrics/evaluation_summary.json` for Page 4 |
| `GET` | `/api/figures/{filename}` | Serves static PNG figures (`confusion_matrix.png`, `global_shap.png`, `cross_well_accuracy.png`) |

---

## 4. Dataset Provenance & Technical Pipeline Specification

### Dataset Provenance (`data/raw/acquisition_metadata.json`)
- **Dataset:** Petrobras **3W Dataset v2.0.0** (License: `CC BY 4.0`)
- **Official Sources:**
  - UCI ML Repository: `https://archive.ics.uci.edu/dataset/540/3w+dataset`
  - Petrobras GitHub: `https://github.com/petrobras/3W`
  - Figshare DOI: `https://doi.org/10.6084/m9.figshare.29205836` (`3w_dataset_2.0.0.zip`, `1,794,819,830` bytes, MD5 `2c23b87b60c5d19ed9cf9559efa6ffa7`)
- **Real-Only Filtering Policy:** Out of `2,228` parquet files in the archive, `1,089` simulated and `20` hand-drawn files are excluded. The system uses **`1,119` real recordings across `40` offshore wells** (`32,872,250` raw 1 Hz rows; `28,843,850` clean labeled rows).
- **Important Note for Fresh Clones:** Large raw binaries (`data/raw/*.zip`, `data/raw/3w_dataset_2.0.0/`) and `.parquet` matrices (`data/processed/*.parquet`) are excluded via `.gitignore` to stay well under GitHub's 100 MB file limit. On a fresh machine, running `python run_pipeline.py` automatically downloads and extracts `3W Dataset 2.0.0` into `data/raw/` and rebuilds `data/processed/`. **Live replay requires `data/raw/3w_dataset_2.0.0/` to be present on disk**, while `/api/health`, `/api/wells`, `/api/recordings`, and `/api/performance` work immediately from tracked artifacts.

### Features, Model, Early Warning & Risk Definitions (`config.yaml`)
- **11 Core Physical Sensors:**
  - *Pressure:* `P-PDG`, `P-TPT`, `P-MON-CKP`, `P-JUS-CKGL`, `P-ANULAR`
  - *Temperature:* `T-TPT`, `T-PDG`, `T-JUS-CKP`
  - *Flow:* `QGL`
  - *Valve:* `ABER-CKP`, `ESTADO-DHSV`
- **Windowing:** `60s` sliding window, `10s` step, causal forward-fill limit `60s`, offline dataset caps `max_windows_per_normal_recording: 150` and `max_windows_per_event_recording: 300`, live replay cap `max_replay_windows: 500` (adaptive causal stride).
- **6 Causal Statistical Features per Sensor (`66` total):** `mean_shift`, `std`, `min_shift`, `max_shift`, `change`, `deviation` (anchored causally to windows `0..9` of the recording, with BUG-03 fallback to the first finite sample for late-online sensors).
- **Single Primary Model (`XGBoost 3.2.0`):**
  - `n_estimators: 120`, `max_depth: 5`, `learning_rate: 0.06`, `subsample: 0.80`, `colsample_bytree: 0.70`, `min_child_weight: 20`, `reg_alpha: 1.5`, `reg_lambda: 5.0`, `use_class_weights: true`, `random_seed: 42`.
  - Trained on **34 wells (`161,250` windows)** in `15.32s`; evaluated on **6 completely unseen wells (`78,587` windows)**: `WELL-00004`, `WELL-00006`, `WELL-00010`, `WELL-00014`, `WELL-00016`, `WELL-00026`.
- **3-State Early-Warning Logic:** Using `P_abn = 1 - P(Normal)`:
  - `NORMAL`: `P_abn < 0.45`
  - `WARNING`: `P_abn >= 0.45` (not yet persistent critical)
  - `CRITICAL`: `P_abn >= 0.65` for `3` consecutive windows
  - **Lead Time:** `steady_state_event_start_time - first_critical_warning_time` computed **only** when a recording has both a pre-event baseline (`>= 60s`) and a labeled steady-state onset (`class in 1..9`); otherwise explicitly reported as unavailable.
- **0–100 Risk Score Formula:**
  $$\text{Risk Score} = 50 \cdot P_{\text{abn}} + 25 \cdot \text{SensorDeviation} + 25 \cdot \min\left(1,\ \frac{\text{ConsecutiveAbnormalWindows}}{5}\right)$$
  Continuous categories: `0–25 Low Risk` (`<= 25.0`), `26–50 Moderate Risk` (`<= 50.0`), `51–75 High Risk` (`<= 75.0`), `76–100 Critical Risk` (`> 75.0`).
- **SHAP Explainability (`ml/explain.py`):** Exact `shap.TreeExplainer` explaining the leading abnormal event class during `WARNING`/`CRITICAL` states (preventing contradictory `WARNING` + `Normal Operation` explanations) and the predicted class during `NORMAL` states. Aggregates 66 feature SHAP values back to the 11 physical sensors and emits top 3 sensors, direction (`Increased`/`Decreased`), top 6 feature bars, and 1 plain-English sentence.

---

## 5. Verified Evaluation Results & Scientific Diagnostic Audit

All numbers below come directly from the frozen artifacts (`reports/metrics/evaluation_summary.json`, `data/processed/window_metadata.parquet`, `models/xgboost_model/final_model.json`) and our read-only in-memory scientific diagnostic audit.

### 5.1 Overall Performance Comparison

| Metric | In-Sample Train (`34` wells) | Unseen Test Holdout (`6` wells) | 5-Fold Cross-Well (`40` wells) |
|---|---:|---:|---:|
| Sample Count (Windows) | 161,250 | 78,587 | 239,837 |
| Window-Weighted Accuracy | 89.00% | **29.06%** | **38.72%** |
| Unweighted Mean Per-Well Accuracy | *Not computed* | **34.25%** | **57.96%** (Median **63.39%**) |
| Macro Precision | *Not computed* | 19.67% | 17.82% |
| Macro Recall | *Not computed* | 14.09% | 27.27% |
| **Macro F1-Score** | 88.11% | **10.97%** | **19.75%** |
| **Weighted F1-Score** | 89.13% | **19.64%** | **28.76%** |
| False-Alarm Rate (FPR, Normal→Abn) | *Not computed* | **3.48%** | 19.40% |
| Missed-Event Rate (FNR, Abn→Normal) | *Not computed* | 57.02% | 71.04% |
| Binary Abnormal Recall (`argmax != 0`) | *Not computed* | 42.98% | 28.96% |

### 5.2 Unseen Test Per-Class Performance & Class Distribution (`n = 78,587`)

| Class | Event Name | Train Win (%) / Wells | Test Win (%) / Wells | Precision | Recall | F1-Score | ROC-AUC | PR-AUC |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **C0** | Normal Operation | 85,065 (52.75%) / 34 | 21,815 (27.76%) / 6 | 0.3941 | 0.9652 | **0.5597** | 0.908 | 0.803 |
| **C1** | Abrupt Increase of BSW | 400 (0.25%) / 2 | 400 (0.51%) / 1 | 0.0000 | 0.0000 | 0.0000 | 0.231 | 0.003 |
| **C2** | Spurious Closure of DHSV | 3,906 (2.42%) / 6 | 200 (0.25%) / 1 | 0.0000 | 0.0000 | 0.0000 | 0.945 | 0.024 |
| **C3** | Severe Slugging | 300 (0.19%) / 1 | 9,300 (11.83%) / 1 | 0.0000 | 0.0000 | 0.0000 | 0.834 | 0.478 |
| **C4** | Flow Instability | 58,800 (36.47%) / 4 | 44,100 (56.12%) / 3 | **0.9494** | 0.0341 | 0.0658 | 0.358 | 0.584 |
| **C5** | Rapid Productivity Loss | 1,400 (0.87%) / 2 | 779 (0.99%) / 1 | 0.2818 | 0.2272 | **0.2516** | 0.807 | 0.185 |
| **C6** | Quick Restriction in PCK | 561 (0.35%) / 1 | 248 (0.32%) / 1 | 0.0000 | 0.0000 | 0.0000 | 0.758 | 0.007 |
| **C7** | Scaling in PCK | 6,800 (4.22%) / 5 | 400 (0.51%) / 1 | 0.0004 | 0.0200 | 0.0008 | 0.506 | 0.005 |
| **C8** | Hydrate in Production Line | 2,200 (1.36%) / 8 | 600 (0.76%) / 1 | 0.3404 | 0.1600 | **0.2177** | **0.988** | 0.330 |
| **C9** | Hydrate in Service Line | 1,818 (1.13%) / 5 | 745 (0.95%) / 2 | 0.0010 | 0.0027 | 0.0015 | 0.823 | 0.024 |

### 5.3 10×10 Unseen Test Confusion Matrix (Actual rows × Predicted columns)

| Actual \ Pred | C0 | C1 | C2 | C3 | C4 | C5 | C6 | C7 | C8 | C9 | Support |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **C0** | **21,056** | 0 | 81 | 0 | 75 | 36 | 0 | 528 | 39 | 0 | 21,815 |
| **C1** | 400 | **0** | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 400 |
| **C2** | 16 | 0 | **0** | 0 | 0 | 0 | 0 | 184 | 0 | 0 | 200 |
| **C3** | 6,653 | 0 | 550 | **0** | 5 | 415 | 0 | 0 | 140 | 1,537 | 9,300 |
| **C4** | 23,074 | 0 | 16 | 0 | **1,502** | 0 | 0 | 19,079 | 0 | 429 | 44,100 |
| **C5** | 342 | 0 | 253 | 0 | 0 | **177** | 0 | 0 | 7 | 0 | 779 |
| **C6** | 248 | 0 | 0 | 0 | 0 | 0 | **0** | 0 | 0 | 0 | 248 |
| **C7** | 392 | 0 | 0 | 0 | 0 | 0 | 0 | **8** | 0 | 0 | 400 |
| **C8** | 504 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | **96** | 0 | 600 |
| **C9** | 743 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | **2** | 745 |
| **Pred Total** | **53,428** | **0** | **900** | **0** | **1,582** | **628** | **0** | **19,799** | **282** | **1,968** | **78,587** |

### 5.4 Early Warning, Binary Detection, Risk Score & SHAP Audit Findings
- **Binary Abnormal-vs-Normal Detection (`1 - P(Normal)`):** Strong unseen-well discrimination with **ROC-AUC = `0.9077`** and **PR-AUC = `0.9508`** (`96.2%` precision / `62.3%` recall at `P(Abn) >= 0.45`).
- **0–100 Risk Score Separation:** True Normal mean **`15.43`** (median `10.40`, p90 `32.76`) vs. True Abnormal mean **`53.87`** (median `58.90`, p90 `79.00`); **ROC-AUC = `0.9312`**, **PR-AUC = `0.9563`** (outperforming raw probability alone).
- **Recording-Level Early Warning (Unseen Test: `329` recordings = `197` abnormal + `132` normal-only):**
  - **Detected abnormal recordings:** **`139 / 197` (`70.6%`)** = `4` `EARLY_DETECTED` + `135` `DETECTED_NO_LEAD_TIME`; `58` `MISSED_EVENT`.
  - **Normal-only false critical warnings:** **`5 / 132` (`3.8%`)**.
  - **Measurable Lead Time (`n = 4`):** Mean **`39.82 min`**, Median **`36.92 min`**, Min/Max **`1532.0s` / `3595.0s`** (`25.5–59.9 min`).
  - **Why only `4` recordings have measurable lead time:** `178 / 197` (`90.4%`) began already inside or `< 60s` before steady-state fault (`100%` of `C3` and `C4` start in fault at window 0), and `5 / 197` (`2.5%`) were transient-only without steady-state onset — leaving only `14 / 197` (`7.1%`) scientifically eligible recordings (`4` detected early, `10` missed inside the 300-window offline cap).
- **TreeSHAP Integrity:** Verified mathematically exact (`max |expected_value + sum(shap) - raw_margin| = 0.000001`). Top global sensors: `P-JUS-CKGL` (`16.6%`), `P-TPT` (`14.4%`), `T-TPT` (`11.8%`), `QGL` (`11.0%`).
- **Pipeline Integrity Verified Clean:** `0` train/test well overlap, `0` duplicate recordings, `0` raw→target label mismatches across `239,837` windows, `0.0000000` feature diff between live re-extraction and `feature_matrix.parquet`, bit-for-bit confusion matrix reproduction.

### 5.5 Verified Root Causes of Low 10-Class Unseen-Well Accuracy (Ranked)
1. **Sensor-Missingness Shift & `NaN`-Routing Overfitting:** `WELL-00010` (`25,950` windows = `33.0%` of Test; `24,900` C4 windows) is missing 7 of 11 sensors including `P-TPT` (`0.0%` NaN in Train C4) while having `P-MON-CKP`, `P-JUS-CKGL`, and `T-PDG` present — matching Train `C7 Scaling in PCK`'s sensor-presence profile. XGBoost's learned `NaN` split directions routed **`19,079` C4 windows into C7** (`1.29%` holdout accuracy on `WELL-00010`).
2. **Offline 300-Window Event Truncation:** `max_windows_per_event_recording: 300` truncated multi-hour transient phases before steady-state fault arrival, leaving `0` steady-state windows in `window_metadata.parquet` for `C1, C7, C8` and `96–99%` transient-only windows for `C2, C5, C9`.
3. **Extreme Class/Well Scarcity & 62× Prior Shift:** `C3` trained on `1` well / `300` windows (`0.19%`) vs. tested on `WELL-00014` (`9,300` windows = `11.83%`); `C6` trained on `1` well (`561` windows). `C1, C3, C6` received `0` predictions despite `C3` ROC-AUC `0.834` and `C6` ROC-AUC `0.758`.
4. **Baseline-Anchor Contamination on Window-0 Faults:** Because `100%` of `C3` and `C4` recordings begin already in fault, anchoring `mean_shift`/`deviation` to windows `0..9` centers `C4` on its own unstable baseline.
5. **Uncalibrated `argmax` Collapse Toward `C0 Normal`:** Six abnormal classes (`C2, C3, C5, C6, C8, C9`) achieve strong ranking (**ROC-AUC `0.758–0.988`**) yet lose `argmax` to `C0 Normal` (`meanP = 0.825`).

### 5.6 Honest Scientific Verdict (What Can vs. Cannot Be Claimed)
- **Can Honestly Claim:**
  - Leak-free, reproducible, single-XGBoost + TreeSHAP end-to-end monitoring system on real 3W 2.0.0 offshore well data.
  - Strong unseen-well **binary abnormal-behaviour detection** (`0.908` ROC-AUC, `0.951` PR-AUC, `70.6%` recording detection at `3.8%` normal FPR).
  - Statistically discriminative, transparent **0–100 model-derived risk indicator** (`0.931` ROC-AUC).
  - Mathematically exact **sensor-level SHAP explanations** (`1e-6` additivity error).
  - **Proof-of-concept early-warning lead time** (`n = 4` measurable unseen recordings, median `36.92 min`) with strict eligibility filtering (no fabricated lead times).
  - Rigorous cross-well diagnostic evidence documenting real-world generalization challenges under heterogeneous instrumentation.
- **Must NOT Claim:**
  - Acceptable 10-class unseen-well fault diagnosis accuracy (`29.06%` / `10.97%` Macro F1 is insufficient for autonomous multiclass diagnosis).
  - Statistically large lead-time validation (`n = 4` is proof-of-concept only).
  - Physical root-cause proof from SHAP or operational safety certification from the 0–100 Risk Score.

---

## 6. Bug Audit Summary & Verification Matrix

### 13 Bugs Found & Fixed Prior to Freeze
| ID | Severity | Component | Issue Fixed |
|---|---|---|---|
| `BUG-01` | Critical | `ml/inference.py`, `ml/explain.py` | `2,358` windows paired `WARNING` status with `Normal Operation` label/SHAP; fixed to report & explain leading abnormal class during `WARNING`/`CRITICAL` (`0` contradictions verified). |
| `BUG-02` | Critical | `App.tsx`, `OverviewPage`, `DetectionExplainPage` | Added `safeWindowIdx` clamping, SHAP state reset on recording change, inline SHAP error rendering, and Play auto-rewind at end of recording. |
| `BUG-03` | High | `ml/features.py` | Late-online sensors had `NaN` baseline and zeroed features; added causal fallback to first finite sample in current window. |
| `BUG-04` | High | `ml/inference.py` | Protected LRU replay cache with `threading.RLock()` for concurrent FastAPI requests. |
| `BUG-05` | High | `ml/warning_and_risk.py`, `RiskCard.tsx` | Closed floating-point gap (`25.1–25.9` falling into Low Risk) using continuous `<= 25 / <= 50 / <= 75 / > 75` cutoffs. |
| `BUG-06` | High | `ml/warning_and_risk.py` | Recorded `first_warning_time` even on direct jump to `CRITICAL` when `consecutive_windows_for_critical == 1`. |
| `BUG-07` | Medium | `backend/service.py`, `backend/main.py` | Return `404` for unknown `well_id` and validate `window_idx >= 0` (`422`) and bounds (`400`). |
| `BUG-08` | Medium | `OverviewPage.tsx` | Preferred `P-TPT/T-TPT/QGL` with automatic fallback to installed sensors so Overview cards don't show `"Not Installed"` on `12/40` wells. |
| `BUG-09` | Medium | `SensorMonitoringPage.tsx` | Added `N/A` badges, friendly uninstalled-sensor message, and formatted `HH:MM:SS` X-axis ticks. |
| `BUG-10` | Medium | `DetectionExplainPage.tsx` | Added `1st Critical` and `Event Onset` markers plus `HH:MM:SS` X-axis ticks. |
| `BUG-11` | Low | `data/processed/`, `ml/__pycache__/` | Removed stale pre-simplification 342-feature JSONs and orphaned `.pyc` files. |
| `BUG-12` | Low | `ModelPerformancePage.tsx` | Added Cross-Well `Acc / W-F1 / M-F1` pills and Per-Event Unseen Test table. |
| `BUG-13` | Low | `ml/features.py` | Replaced thread-unsafe `warnings.catch_warnings()` with masked NumPy reductions (`0` project warnings). |

### Final Frozen Verification Status
| Verification Check | Status | Details |
|---|---|---|
| `python run_pipeline.py` | **PASSED** | Exit `0`, `296.3s`, `0` warnings; saved frozen model, catalog, metrics, figures & report. |
| `python -m pytest tests/test_acceptance.py -v` | **PASSED (6 / 6)** | `14.98s`; tests data integrity, causal features, model reload parity, warning/risk math, SHAP additivity & FastAPI endpoints. |
| `cd frontend; npm run build` | **PASSED** | `tsc -b && vite build` clean (`0` TypeScript/Vite errors). |
| Live HTTP & Vite Proxy Checks (`127.0.0.1:5173/api/...`) | **PASSED** | `200 OK` on all 6 endpoints + error status checks (`404`, `422`, `400`). |
| Automated Browser Visual QA (Chrome DevTools MCP) | **NOT EXECUTED** | `chrome_devtools` MCP server was not connected in the test environment; manually verify charts & layout in Chrome at `http://127.0.0.1:5173/`. |

---

## 7. Exact Commands to Setup, Run & Demonstrate

### First-Time Setup (Windows PowerShell)
```powershell
# 1. Install Python dependencies
pip install -r requirements.txt

# 2. Install Frontend dependencies
cd frontend
npm install
cd ..

# 3. Acquire 3W Dataset 2.0.0 (if data/raw/3w_dataset_2.0.0/ is missing) & train/evaluate
#    (Skip if data/raw/3w_dataset_2.0.0/ and models/ are already present locally)
python run_pipeline.py
```

### Run Automated Acceptance Tests
```powershell
python -m pytest tests/test_acceptance.py -v
```

### Start Localhost Application (Two Terminals)
```powershell
# Terminal 1 — FastAPI Backend (loads saved XGBoost model once, no retraining)
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```
```powershell
# Terminal 2 — 4-Page React Dashboard
cd frontend
npm run dev
```
- **Dashboard UI:** `http://127.0.0.1:5173/`
- **Backend Health:** `http://127.0.0.1:8000/api/health`
- **Swagger API Docs:** `http://127.0.0.1:8000/docs`

### Recommended Viva / Presentation Demo Flow
1. Open `http://127.0.0.1:5173/` on **Page 1 (Overview Dashboard)**.
2. Select an unseen test well (e.g., `WELL-00016` or `WELL-00004`) and an event recording in the top **ReplayBar**, then click **Play**.
3. Show live sensor values, predicted event, confidence, **Risk Score (0–100)** with disclaimer, **Early-Warning Status** (`NORMAL → WARNING → CRITICAL`), and recent alerts updating from real 3W observations.
4. Switch to **Page 2 (Sensor Monitoring)** to inspect real grouped Pressure, Temperature, Flow, and Valve time series.
5. Switch to **Page 3 (Event Detection & Explanation)** to show per-event probabilities, abnormal probability timeline with `1st Critical` / `Event Onset` markers, **Top 3 Influential Sensors**, SHAP bar chart, and the generated plain-English explanation.
6. Switch to **Page 4 (Model Performance)** to present the real unseen-well test results, 10×10 confusion matrix, 5-fold cross-well validation, and early-warning/lead-time statistics honestly.

---

## 8. Prioritized Roadmap for Future Work (Post-Freeze)

If the project owner lifts the freeze for a v3.0 iteration, the scientific diagnostic audit identifies these highest-impact improvements (while preserving the single-XGBoost constraint):

1. **Mitigate Sensor-Missingness Overfitting (Highest Impact):** Apply random sensor-mask dropout augmentation during XGBoost training so trees cannot exploit missingness signatures (which caused `19,079` `C4 → C7` misclassifications on `WELL-00010`), or test explicit median/domain-invariant imputation paired with missingness regularization.
2. **Remove / Stratify the 300-Window Event Cap:** Replace `max_windows_per_event_recording: 300` with stratified sampling across pre-event, transient, and steady-state phases so `C1, C7, C8` retain steady-state windows and lead-time evaluation covers full recordings.
3. **Decouple Binary Detection & Multiclass Calibration:** Tune probability calibration (e.g., temperature scaling / out-of-fold per-class thresholds) on `P_abn = 1 - P(Normal)` and abnormal class scores to recover recall for high-ROC-AUC classes (`C2: 0.945`, `C8: 0.988`, `C3: 0.834`, `C9: 0.823`, `C5: 0.807`, `C6: 0.758`) without adding a second ML algorithm family.
4. **Address Window-0 Fault Baseline Contamination:** Incorporate absolute physical range/variability features (e.g., normalized rolling variance, FFT/oscillation periodicity for slugging/flow instability) alongside relative shifts so faults that begin at window 0 (`100%` of `C3` and `C4`) are not centered away.
5. **Sync `README.md` Section 3 Metrics:** Update `README.md` Section 3 to mirror `reports/metrics/evaluation_summary.json` (`29.06%` / `38.72%` / `139/197` / `n=4`) once documentation edits are unfrozen.
