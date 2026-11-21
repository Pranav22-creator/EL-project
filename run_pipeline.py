"""
End-to-end reproducible ML pipeline orchestrator:
  1. Acquire / verify 3W Dataset 2.0.0 under data/raw/
  2. Auto-inspect dataset schema, wells, sensors, and class distributions
  3. Validate, causally clean, window, extract features, well-wise split, and fit train-only preprocessor
  4. Train Baseline, Tuned, and Final XGBoost models (XGBoost ONLY)
  5. Evaluate on unseen test wells, run cross-well validation, early-warning validation,
     global SHAP, error analysis, figures, and automated validation report
"""

from __future__ import annotations

import argparse
import logging
import time

from ml.config_loader import load_config
from ml.data_loader import inspect_dataset
from ml.dataset_acquisition import acquire_3w_dataset
from ml.evaluation import run_full_evaluation
from ml.preprocessing import build_processed_dataset
from ml.train_xgboost import train_xgboost_models

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("run_pipeline")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the reproducible 3W Oil-Well Explainable Early-Warning ML Pipeline."
    )
    parser.add_argument("--config", type=str, default=None, help="Optional path to config.yaml")
    parser.add_argument(
        "--skip-download",
        action="store_true",
        help="Skip automatic dataset acquisition step (assume data/raw/ is already populated).",
    )
    parser.add_argument(
        "--reinspect",
        action="store_true",
        help="Force re-running raw dataset inspection even if dataset_inspection.json exists.",
    )
    args = parser.parse_args()

    t_start = time.perf_counter()
    config = load_config(args.config)

    if not args.skip_download:
        logger.info("STEP 1/5: Acquiring / verifying 3W Dataset 2.0.0...")
        acquire_3w_dataset(config)
    else:
        logger.info("STEP 1/5: Skipping download as requested.")

    from ml.config_loader import resolve_path
    insp_path = resolve_path(config["dataset"]["processed_dir"]) / "dataset_inspection.json"
    if args.reinspect or not insp_path.exists():
        logger.info("STEP 2/5: Inspecting raw 3W Dataset 2.0.0 structure...")
        inspect_dataset(config)
    else:
        logger.info("STEP 2/5: Reusing existing dataset inspection (%s). Pass --reinspect to refresh.", insp_path)

    logger.info("STEP 3/5: Validating, preprocessing, windowing, feature extraction & well-wise splitting...")
    build_processed_dataset(config)

    logger.info("STEP 4/5: Training Baseline, Tuned, and Final XGBoost models...")
    train_xgboost_models(config)

    logger.info("STEP 5/5: Running Unseen-Well, Cross-Well, Early-Warning, SHAP & Error Analysis Evaluation...")
    summary = run_full_evaluation(config)

    elapsed = time.perf_counter() - t_start
    logger.info("======================================================================")
    logger.info("PIPELINE COMPLETED SUCCESSFULLY in %.1f seconds!", elapsed)
    logger.info(
        "Final Unseen Test -> Accuracy: %.4f | Macro F1: %.4f | Weighted F1: %.4f | FPR: %.4f | FNR: %.4f",
        summary["final_test_metrics"]["accuracy"],
        summary["final_test_metrics"]["macro_f1"],
        summary["final_test_metrics"]["weighted_f1"],
        summary["final_test_metrics"]["false_positive_rate"],
        summary["final_test_metrics"]["false_negative_rate"],
    )
    logger.info("======================================================================")


if __name__ == "__main__":
    main()
