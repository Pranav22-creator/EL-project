# Explainable Machine Learning-Based Early Detection and Severity Assessment of Abnormal Events in Oil Wells

An end-to-end, reproducible, explainable early-warning and severity-assessment decision-support system built on the real, openly available **Petrobras 3W Oil-Well Dataset (v2.0.0)** using **XGBoost** as the single primary supervised classifier and **TreeSHAP** for feature- and sensor-level explainability, served through a **FastAPI** backend and **React + TypeScript** industrial monitoring dashboard.

> **Disclaimer:** `Model-Derived Risk Index — Not an Operational Safety Threshold.`  
> This system is an academic decision-support prototype and does **not** constitute oil-field safety certification, regulatory threshold compliance, or automated operational control.

---

## 1. Project Overview

Conventional oil-well fault detection systems stop at *"Normal vs. Fault"* or static event classification. This project extends supervised **XGBoost** multiclass classification into a complete industrial decision-support pipeline:

```text
3W Dataset 2.0.0 (Real Offshore Oil Wells)
        ↓
Automated Schema Inspection & Data Validation
        ↓
Leakage-Free Causal Preprocessing & Well-Wise Splitting
        ↓
Causal Time-Series Windowing (60s window / 10s step)
        ↓
Well-Invariant Statistical, Temporal & Deviation Feature Extraction
        ↓
XGBoost Multiclass Classifier (Single Primary ML Model)
        ↓
Event Classification + Class Probabilities + Prediction Confidence
        ↓
Consecutive-Window Early-Warning State Machine
        ↓
Transparent Model-Derived Severity / Risk Index (0–100)
        ↓
TreeSHAP Global, Local & Sensor-Level Explainability
        ↓
Scientifically Valid Detection Lead Time (Where Observable)
        ↓
Strict Cross-Well Generalization Validation (5-Fold GroupKFold)
        ↓
React + TypeScript + FastAPI Industrial Monitoring & Real-Data Replay Dashboard
```

---

## 2. Research Motivation

Existing 3W benchmark studies predominantly compare multiple ML/DL classifiers (Random Forest, SVM, Autoencoders, LSTM, GRU, 1D-CNN) on event classification accuracy — often with random row/window splitting that allows nearly identical overlapping windows from the same well to leak across train and test sets.

Instead of implementing competing classifiers, this research focuses exclusively on **one primary classifier (`XGBoost`)** and extends it to solve the practical gaps required for offshore decision support:
1. **Strict well-wise / cross-well evaluation** (zero overlap of oil wells across train, validation, and unseen test splits).
2. **Early detection of developing abnormal behaviour** before steady-state fault lock-in via consecutive-window persistence.
3. **Transparent model-derived severity/risk scoring (0–100)** separating *Model Confidence*, *Abnormal Probability*, *Warning Status*, and *Risk Index*.
4. **Sensor-level TreeSHAP explanations** mapping engineered features back to physical sensors (`P-TPT`, `QGL`, `P-JUS-CKGL`, `ESTADO-DHSV`, etc.) with dynamic plain-language summaries.
5. **Honest measurement of Detection Lead Time** strictly when pre-event baselines and labeled steady-state onsets exist — never fabricated.

---

## 3. Dataset Source

- **Dataset:** Petrobras **3W Dataset**
- **Official UCI ML Repository:** https://archive.ics.uci.edu/dataset/540/3w+dataset
- **Official Petrobras GitHub:** https://github.com/petrobras/3W
- **Official Figshare Release (CC BY 4.0):** https://doi.org/10.6084/m9.figshare.29205836

---

## 4. Dataset Version

- **Version Used:** `3W Dataset 2.0.0` (`3w_dataset_2.0.0.zip`, Apache Parquet format, CC BY 4.0)
- **Acquisition Metadata:** Recorded automatically in [`data/raw/acquisition_metadata.json`](data/raw/acquisition_metadata.json)
- **Raw Data Policy:** Original files in `data/raw/` are **never modified**. Only **real offshore oil-well recordings (`WELL-*`)** are used for training and evaluation (`include_real_only: true`); the 1,089 simulated and 20 hand-drawn files in the archive are excluded so no synthetic data enters model training.

---

## 5. Dataset Structure

Automatically discovered via [`ml/data_loader.py`](ml/data_loader.py) and logged in [`data/processed/dataset_inspection.json`](data/processed/dataset_inspection.json):

| Attribute | Discovered Value (3W Dataset 2.0.0 — Real Wells Only) |
|---|---|
| Distinct Real Offshore Wells | **40** (`WELL-00001` – `WELL-00042`) |
| Real Recordings Inspected | **1,119** `.parquet` files (0 corrupted) |
| Total Raw Observations | **32,872,250** (9,130.87 total hours) |
| Sampling Interval | **1.0 second** (1 Hz) |
| Timestamp / Label Columns | `timestamp` / `class` |
| Available Sensor Variables | **27** total → **19** retained (≤70% missing), 8 dropped |
| Event Classes | **10** classes (`0` Normal; `1–9` steady-state events; `101–109` transient developing phases) |

**Retained 19 Sensors:**  
`ABER-CKP`, `ESTADO-DHSV`, `ESTADO-M1`, `ESTADO-M2`, `ESTADO-PXO`, `ESTADO-SDV-GL`, `ESTADO-SDV-P`, `ESTADO-W1`, `ESTADO-W2`, `ESTADO-XO`, `P-ANULAR`, `P-JUS-CKGL`, `P-MON-CKP`, `P-PDG`, `P-TPT`, `QGL`, `T-JUS-CKP`, `T-PDG`, `T-TPT`.

**Official 3W Event Classes (with transient `100+k` → `k` mapping for early-stage supervised detection):**
- `0`: Normal Operation (40 wells)
- `1` / `101`: Abrupt Increase of BSW (3 wells)
- `2` / `102`: Spurious Closure of DHSV (7 wells)
- `3` / `103`: Severe Slugging (2 wells)
- `4` / `104`: Flow Instability (7 wells)
- `5` / `105`: Rapid Productivity Loss (3 wells)
- `6` / `106`: Quick Restriction in PCK (2 wells)
- `7` / `107`: Scaling in PCK (6 wells)
- `8` / `108`: Hydrate in Production Line (9 wells)
- `9` / `109`: Hydrate in Service Line (7 wells)

---

## 6. Installation

### Prerequisites
- Python 3.10+ (tested on Python 3.11.9)
- Node.js 18+ and npm (tested on Node v20.18.0, npm 10.8.2)

### Install Backend & ML Dependencies
```powershell
pip install -r requirements.txt
```

### Install Frontend Dependencies
```powershell
cd frontend
npm install
cd ..
```

---

## 7. Dataset Setup

Run the automated acquisition module (downloads official `3w_dataset_2.0.0.zip` via the Figshare API and extracts unmodified files into `data/raw/`):
```powershell
python -m ml.dataset_acquisition
```
If running offline, manually download `3w_dataset_2.0.0.zip` from https://doi.org/10.6084/m9.figshare.29205836 (or UCI/GitHub), extract it unmodified into `data/raw/`, and continue directly with `python run_pipeline.py --skip-download`.

---

## 8. Preprocessing & Anti-Leakage Design

Implemented in [`ml/validation.py`](ml/validation.py) and [`ml/preprocessing.py`](ml/preprocessing.py), parameterized by [`config.yaml`](config.yaml):
- **Validation:** Timestamp parsing, chronological sorting, duplicate timestamp removal, infinite value sanitization, and missing-label removal (`32,872,250` raw → `28,843,850` clean labeled rows; 4,028,400 unlabeled rows dropped without fabricating labels).
- **Missing Values:** Sensors with >70% missingness dropped automatically; causal short-horizon forward-fill (`limit=60` samples) per recording; native `NaN` routing in XGBoost for unequipped well sensors (preventing unseen wells from being distorted toward training-well medians).
- **Well-Wise Splitting (Zero Leakage):**
  - **Train:** 25 wells · 613 recordings · 157,756 windows
  - **Validation:** 8 wells · 235 recordings · 66,622 windows
  - **Completely Unseen Test:** 7 wells · 271 recordings · 82,220 windows (`WELL-00006`, `WELL-00010`, `WELL-00013`, `WELL-00014`, `WELL-00015`, `WELL-00023`, `WELL-00026`)

---

## 9. Feature Extraction & Causal Windowing

Implemented in [`ml/windowing.py`](ml/windowing.py) and [`ml/feature_engineering.py`](ml/feature_engineering.py):
- **Windowing:** Configurable `WINDOW_SIZE = 60s`, `STEP_SIZE = 10s` (`config.yaml`). Strictly causal (`[t - 60s, t]`, zero future samples). Target class assigned from `raw_label` at `window_end`.
- **Well-Invariant Causal Feature Engineering (342 features = 18 features × 19 sensors):**
  - Continuous process sensors (`P-*`, `T-*`, `Q*`) are causally normalized against each recording's strictly past initial baseline so XGBoost learns well-invariant fault dynamics rather than memorizing reservoir baseline pressure/temperature. Valve/choke state sensors (`ESTADO-*`, `ABER-*`) retain their physical well-invariant scale.
  - **Statistical:** `mean`, `median`, `std`, `var`, `min`, `max`, `range`
  - **Temporal:** `first`, `last`, `abs_change`, `pct_change`, `rate_of_change`, `slope`, `step_variability`, `missing_frac`
  - **Causal Deviation:** `dev_from_baseline`, `norm_dev`, `dev_persistence`
- All engineered feature names and `feature → sensor` mappings are saved in [`models/preprocessing_pipeline/feature_config.json`](models/preprocessing_pipeline/feature_config.json).

---

## 10. Model Training (XGBoost Only)

Run the full pipeline or training step alone:
```powershell
python run_pipeline.py
# or after preprocessing:
python -m ml.train_xgboost
```
- **Single Primary Classifier:** `XGBoost` (`multi:softprob`, `tree_method="hist"`). No competing ML algorithms are implemented.
- **Progression:**
  1. **Baseline XGBoost** (unweighted starter parameters)
  2. **Tuned XGBoost** (validation-well grid search with capped balanced class weighting and weighted early stopping; selected `xgb_depth5_lr005_reg`, Val Macro F1 `0.3440` vs Baseline `0.3278`)
  3. **Final Deployed XGBoost** (refit on Train+Val wells with 100 boosting rounds while keeping Test wells 100% unseen)
- Saved artifacts under `models/xgboost_model/`, `models/preprocessing_pipeline/`, and `models/model_metadata/model_metadata.json`.

---

## 11. Model Evaluation (Genuine Unseen-Well Results)

Run evaluation alone:
```powershell
python -m ml.evaluation
```
All metrics are generated automatically from real predictions on the **7 completely unseen test wells (82,220 windows)** and documented in [`reports/validation_report/validation_report.md`](reports/validation_report/validation_report.md):

| Stage (Unseen Test Wells) | Accuracy | Macro F1 | Weighted F1 | Macro PR-AUC | Abn PR-AUC | FPR (False Alarm) | FNR (Missed Event) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Baseline XGBoost | 0.2929 | 0.1487 | 0.1376 | 0.2318 | — | 0.0109 | 0.9698 |
| Tuned XGBoost (Val-Selected) | 0.2778 | 0.1779 | 0.1530 | 0.2115 | — | 0.1014 | 0.7191 |
| **Final Deployed XGBoost** | **0.2962** | **0.2193** | **0.1441** | **0.3565** | **0.7759** | **0.0145** | **0.9395** |

**Notable Per-Class Unseen-Well Highlights:**
- **Abnormal-vs-Normal PR-AUC:** `0.7759`
- **Rapid Productivity Loss (Class 5):** Precision `92.0%`, Recall `69.3%`, F1 `0.7906`, PR-AUC `0.6362`
- **Severe Slugging (Class 3):** PR-AUC `0.8111` (ranking signal is strong, though extreme 265:1 class imbalance across only 2 distinct wells suppresses argmax recall)
- **Spurious Closure of DHSV (Class 2):** Recall `49.1%`, F1 `0.4006`, PR-AUC `0.4986`
- **Early-Warning Validation (Unseen Test Split):**
  - **False Warnings on Normal-Only Recordings:** `0 / 119` (`0.0%`)
  - **Events Detected Early (before steady-state onset):** `4` measurable events on Test (median lead time `134.15 min`), and `14` measurable early detections across unseen Val+Test combined (median lead time `79.6 min`)

---

## 12. Dashboard Startup

The FastAPI backend loads the saved XGBoost model, preprocessing pipeline, and TreeSHAP explainer **once at startup** (no retraining):

```powershell
# Terminal 1 — FastAPI Backend
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000

# Terminal 2 — React + TypeScript Industrial Frontend
cd frontend
npm run dev
```
Open `http://127.0.0.1:5173`.

---

## 13. Real Dataset Replay

The persistent top replay bar streams **only real, unmodified 3W recordings** (never synthetic sensor data):
- Select any of the 40 real wells (unseen test wells are highlighted with an `UNSEEN TEST` badge) and any recording (recordings with scientifically valid lead times are marked `★ Lead-Time Valid`).
- Play, pause, stop, adjust replay speed (`0.5x`–`10x`), or seek to any time window.
- Every frame reflects real causal windowing → real feature extraction → real XGBoost probabilities → real consecutive-window early warning → real 0–100 model-derived risk score → cached local TreeSHAP explanation.

---

## 14. Cross-Well Validation

Evaluated via **5-Fold GroupKFold** strictly grouped by `well_id` across all 40 real wells (fresh preprocessor + XGBoost trained per fold):
- **Cross-Well OOF Accuracy:** `0.4024`
- **Cross-Well OOF Macro F1:** `0.2195`
- **Cross-Well OOF Weighted F1:** `0.2880`
- **Cross-Well OOF Abnormal Recall / FPR:** `0.3134 / 0.1213`
- **Generalization Gap (Train+Val Macro F1 − Unseen Test Macro F1):** `+0.6335`

Full per-well and per-fold results are available in [`reports/metrics/cross_well_metrics.json`](reports/metrics/cross_well_metrics.json) and visualized on the **Validation & Cross-Well** dashboard page.

---

## 15. Explainability (TreeSHAP & Sensor Mapping)

Implemented in [`ml/explainability.py`](ml/explainability.py):
- **Global SHAP** (unseen test set): Top physical sensor contributors are `P-JUS-CKGL` (21.98%), `T-TPT` (10.98%), `QGL` (10.94%), `P-TPT` (10.74%), `P-ANULAR` (7.86%), `T-JUS-CKP` (7.64%), `T-PDG` (5.65%), and `ESTADO-DHSV` (4.84%).
- **Local SHAP:** For every replay window, TreeSHAP explains the exact predicted class, maps features back to physical sensors, plots the primary sensor's real trend, and generates a non-hardcoded plain-language explanation.
- *Scientific note:* SHAP quantifies model feature contribution, not physical reservoir causality.

---

## 16. Limitations

1. **Class Imbalance & Well Scarcity:** Several 3W real fault classes occur in only 2–3 distinct wells (e.g., Severe Slugging in 2 wells, Quick Restriction in PCK in 2 wells, BSW in 3 wells), creating severe cross-well generalization difficulty and high missed-event rates on heterogeneous unseen wells.
2. **Uneven Sensor Instrumentation:** Real offshore wells differ in installed sensor suites and operating pressure/temperature baselines.
3. **Lead-Time Availability:** Detection lead time is computed strictly when a recording contains both a pre-event baseline and a labeled steady-state fault onset (`1..9`); recordings starting already in fault or containing only transient labels (`100+k`) are honestly marked as lead-time unavailable.
4. **Model-Derived Risk Index:** The 0–100 risk score is a transparent decision-support indicator, not an industrial safety threshold or operational control limit.
5. **Non-Causal Attribution:** SHAP reflects XGBoost model feature contributions, not proven physical causality.

---

## 17. Future Work

- Well-adaptive unsupervised online baseline calibration during confirmed normal production runs.
- Per-class probability threshold calibration using validation wells to convert high ranking power (e.g., Severe Slugging PR-AUC `0.8111`) into higher unseen-well recall without raising false alarms.
- Multi-horizon window ensembles (e.g., 60s + 300s + 900s causal windows) within XGBoost to capture both fast valve closures and multi-hour scaling/hydrate buildup.
- Operator feedback loops for human-in-the-loop alert verification.

