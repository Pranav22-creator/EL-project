# Explainable Machine Learning-Based Early Detection and Severity Assessment of Abnormal Events in Oil Wells

A clean, understandable, end-to-end decision-support system built on the real **Petrobras 3W Oil-Well Dataset (v2.0.0)** using a single **XGBoost Classifier** and **SHAP** explainability, served via **FastAPI** and a **4-page React industrial dashboard**.

> **Important Note:** `Model-Derived Research Indicator - Not an Industrial Safety Threshold.`

---

## 1. Simplified Project Structure

```text
EL 1/
├── config.yaml                       # All thresholds, sensors, and model settings in one file
├── run_pipeline.py                   # One-command pipeline: Load -> Clean -> Features -> Train -> Evaluate
├── requirements.txt                  # Python packages
├── README.md                         # Project guide & viva explanation
├── RUN_INSTRUCTIONS.md               # Exact startup commands
├── data/
│   ├── raw/                          # Unmodified official 3W Dataset 2.0.0 files
│   └── processed/                    # Cleaned window features & recording catalog
├── ml/                               # 6 clean, plain-English ML modules
│   ├── dataset.py                    # 1-2. Load, clean, and window real 3W recordings (60s / 10s step)
│   ├── features.py                   # 3. Extract 6 simple statistical features per sensor (66 total)
│   ├── warning_and_risk.py           # 4. 3-state Early Warning + 0-100 Risk Score + Lead Time
│   ├── explain.py                    # 5. TreeSHAP -> Top 3 sensors + 1 plain-English sentence
│   ├── train_and_evaluate.py         # 6. Train single XGBoost + Test, Cross-Well & Early-Warning eval
│   └── inference.py                  # Load saved model once & run real dataset replay
├── models/
│   ├── xgboost_model/final_model.json
│   ├── preprocessing_pipeline/       # label_encoder.joblib, feature_config.json
│   └── model_metadata/model_metadata.json
├── reports/
│   ├── metrics/evaluation_summary.json
│   ├── figures/                      # confusion_matrix.png, global_shap.png, cross_well_accuracy.png
│   └── validation_report/validation_report.md
├── backend/                          # 2 clean FastAPI files (6 endpoints)
│   ├── service.py                    # Loads saved model once & serves replay, SHAP, and metrics
│   └── main.py                       # FastAPI REST API
├── frontend/                         # 4-page React + TypeScript industrial dashboard
│   └── src/
│       ├── App.tsx                   # Clean 4-page navigation + simple ReplayBar
│       ├── components/               # ReplayBar, RiskCard, StatusBadge, ConfusionMatrix
│       └── pages/
│           ├── OverviewPage.tsx          # Page 1: Overview Dashboard
│           ├── SensorMonitoringPage.tsx  # Page 2: Sensor Monitoring
│           ├── DetectionExplainPage.tsx  # Page 3: Event Detection & Explanation
│           └── ModelPerformancePage.tsx  # Page 4: Model Performance
└── tests/
    └── test_acceptance.py            # Automated end-to-end verification tests
```

---

## 2. How Each Major Component Works (What / Why / How / Output)

### A. Real Dataset Loading & Cleaning (`ml/dataset.py`)
- **What it does:** Reads unmodified real offshore oil-well recordings (`WELL-*`) from **3W Dataset 2.0.0**, cleans missing timestamps/labels, and groups 1-second readings into 60-second time windows updated every 10 seconds.
- **Why it is required:** Raw 3W files contain 32.87 million 1-second readings, occasional unlabeled rows, and simulated/hand-drawn files (excluded so training uses only real field data).
- **How it works:** Keeps only the 1,119 real recordings across 40 wells, forward-fills brief sensor dropouts (up to 60s using past values only), and maps developing transient labels (`101–109`) to their event type (`1–9`) while keeping true steady-state onset times for lead-time measurement.
- **Output:** Clean 60-second causal time windows (`239,837` total windows across 40 wells).

### B. Simple Statistical Feature Extraction (`ml/features.py`)
- **What it does:** Summarizes each 60-second window into **6 understandable features** for each of the **11 core physical sensors** (Pressure, Temperature, Flow, and Key Valves) = **66 total features**:
  1. `mean_shift` — Average shift compared to the well's starting baseline
  2. `std` — Standard deviation (how much the sensor fluctuates)
  3. `min_shift` — Lowest dip compared to starting baseline
  4. `max_shift` — Highest spike compared to starting baseline
  5. `change` — Net change from start to end of the 60-second window (`last - first`)
  6. `deviation` — Standardized deviation from the well's recent causal baseline (`-5` to `+5`)
- **Why it is required:** Different offshore wells naturally operate at different baseline pressures and temperatures (e.g., 140 bar vs 220 bar). Measuring shifts relative to each well's own starting baseline lets the model generalize to completely unseen wells.
- **Output:** A 66-column numeric matrix with direct mapping from every feature back to its physical sensor.

### C. Single Primary ML Model (`ml/train_and_evaluate.py`)
- **What it does:** Trains **one XGBoost Classifier** on 34 training wells (`161,250` windows) and tests it on 6 completely unseen wells (`78,587` windows), plus runs 5-fold cross-well validation across all 40 wells.
- **Why it is required:** XGBoost handles tabular sensor statistics, non-linear thresholds, class imbalance, and missing sensors natively without requiring competing ML models.
- **Output:** Saved model (`models/xgboost_model/final_model.json`), predicted event class, probability of each event, and prediction confidence.

### D. Simple 3-State Early Warning & Detection Lead Time (`ml/warning_and_risk.py`)
- **What it does:** Watches the abnormal event probability (`1 - P(Normal)`) over consecutive time windows and assigns one of **three clear states**:
  - **NORMAL:** Abnormal probability `< 45%`
  - **WARNING:** Abnormal probability `>= 45%` (abnormal behaviour is developing)
  - **CRITICAL:** Abnormal probability `>= 65%` for **3 consecutive windows** (persistent abnormal behaviour)
- **Why it is required:** Prevents false alarms from a single noisy spike while flagging developing abnormalities before full steady-state failure.
- **Lead Time:** Calculated strictly as `Steady-State Event Start Time - First Critical Warning Time` **only** when a recording contains both a pre-event baseline and a labeled steady-state onset.

### E. Simple 0–100 Risk Score (`ml/warning_and_risk.py`)
- **Formula:**
  `Risk Score (0–100) = (50 × Abnormal Probability) + (25 × Sensor Deviation) + (25 × How Long Abnormal Behaviour Continued)`
- **Categories:** `0–25 Low Risk` · `26–50 Moderate Risk` · `51–75 High Risk` · `76–100 Critical Risk`
- **Why it is required:** Gives operators a single intuitive severity indicator combining probability, sensor magnitude, and duration. Clearly labeled as a research indicator, not a safety threshold.

### F. Simple SHAP Explainability (`ml/explain.py`)
- **What it does:** Runs `shap.TreeExplainer` on the XGBoost prediction and displays:
  - The **top 3 most influential sensors**
  - Whether each sensor **Increased** or **Decreased** the predicted event probability
  - A simple **feature-importance bar chart** (top 6 measurements)
  - **One short plain-English explanation** derived strictly from real SHAP values.

---

## 3. Real Evaluation Results (3W Dataset 2.0.0 — Unseen Wells)

Full automated report: [`reports/validation_report/validation_report.md`](reports/validation_report/validation_report.md)

| Metric | Real Result |
|---|---|
| Real Wells / Recordings Used | **40 wells** (34 train / 6 completely unseen test) · **1,119 recordings** |
| Training / Unseen Test Windows | **161,250** train / **78,587** unseen test (`66` features) |
| Unseen Test Accuracy / Weighted F1 / Macro F1 | **27.60%** / **17.25%** / **10.57%** |
| Unseen Test False-Alarm Rate (Normal → Abnormal) | **3.81%** |
| 5-Fold Cross-Well Accuracy / Weighted F1 / Macro F1 | **35.87%** / **27.80%** / **18.44%** |
| Unseen Event Recordings Detected (Early + Detected) | **159 / 197 (80.7%)** (38 missed) |
| False Critical Warnings on Normal-Only Recordings | **6 / 132 (4.5%)** |
| Measurable Early Lead Time (Unseen Test, n=5) | Median **40.78 min** · Mean **293.94 min** (min 24.7 min) |
| Top 3 Global Influential Sensors (SHAP) | `P-JUS-CKGL` (17.4%), `P-TPT` (14.4%), `T-TPT` (11.1%) |

---

## 4. Exact Commands to Run

```powershell
# 1. Install dependencies (first time only)
pip install -r requirements.txt
cd frontend; npm install; cd ..

# 2. Run the ML pipeline (downloads 3W 2.0.0 if missing, trains XGBoost, saves model & metrics)
python run_pipeline.py

# 3. Verify automated tests
python -m pytest tests/test_acceptance.py -v

# 4. Start FastAPI Backend (Terminal 1)
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000

# 5. Start 4-Page React Dashboard (Terminal 2)
cd frontend
npm run dev
```
Open **http://127.0.0.1:5173/** in your browser.
