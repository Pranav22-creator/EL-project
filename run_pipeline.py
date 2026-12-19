"""
One-Command Reproducible ML Pipeline Runner.

Executes the clean 6-step workflow:
  1. Verify / acquire unmodified 3W Dataset 2.0.0 in data/raw/
  2. Clean real offshore oil-well recordings and slice into 60s causal windows
  3. Extract 6 simple statistical features per core physical sensor
  4. Split wells strictly into Training Wells (75%) and Unseen Test Wells (25%)
  5. Train ONE XGBoost Classifier and save it to models/xgboost_model/final_model.json
  6. Evaluate on unseen test wells, run 5-fold cross-well validation, early-warning
     lead-time analysis, SHAP explainability, and write reports/figures
"""

from __future__ import annotations

import logging

from ml.train_and_evaluate import run_training_and_evaluation

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)

if __name__ == "__main__":
    run_training_and_evaluation()
