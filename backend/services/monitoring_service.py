"""
Monitoring Service connecting the FastAPI layer to saved ML artifacts,
evaluation reports, and real 3W dataset replay inference.

NEVER retrains the model on startup; loads saved XGBoost model, preprocessing
pipeline, SHAP explainer, and precomputed evaluation JSONs once.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

from ml.config_loader import load_config, resolve_path
from ml.inference import OilWellInferenceEngine

logger = logging.getLogger("monitoring_service")


def _load_json_safe(path: Path) -> Optional[Dict[str, Any]]:
    if not path.exists():
        return None
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


class MonitoringService:
    """Singleton service powering all dashboard API endpoints with real data & predictions."""

    def __init__(self, config_path: str | None = None):
        self.config = load_config(config_path)
        self.processed_dir = resolve_path(self.config["dataset"]["processed_dir"])
        self.metrics_dir = resolve_path(self.config["paths"]["metrics_dir"])
        self.figures_dir = resolve_path(self.config["paths"]["figures_dir"])
        self.report_dir = resolve_path(self.config["paths"]["validation_report_dir"])

        self.engine: Optional[OilWellInferenceEngine] = None
        self.startup_error: Optional[str] = None

        self.inspection: Optional[Dict[str, Any]] = None
        self.prep_config: Optional[Dict[str, Any]] = None
        self.recording_timings: Dict[str, Dict[str, Any]] = {}
        self.well_to_split: Dict[str, str] = {}
        self.recording_index: Dict[str, Dict[str, Any]] = {}
        self.wells_catalog: List[Dict[str, Any]] = []

        self._initialize()

    def _initialize(self) -> None:
        try:
            self.engine = OilWellInferenceEngine(self.config)
            self.inspection = _load_json_safe(self.processed_dir / "dataset_inspection.json")
            self.prep_config = _load_json_safe(self.processed_dir / "preprocessing_config.json")
            self.recording_timings = _load_json_safe(self.processed_dir / "recording_timings.json") or {}

            if self.prep_config and "splits" in self.prep_config:
                for split_name, info in self.prep_config["splits"].items():
                    for wid in info.get("wells", []):
                        self.well_to_split[wid] = split_name

            self._build_catalogs()
            logger.info(
                "MonitoringService initialized: %d wells, %d recordings indexed.",
                len(self.wells_catalog),
                len(self.recording_index),
            )
        except Exception as exc:
            self.startup_error = str(exc)
            logger.error("MonitoringService failed to load artifacts: %s", exc)

    def _build_catalogs(self) -> None:
        if not self.inspection:
            return
        class_names = {int(k): str(v) for k, v in self.config["dataset"]["class_names"].items()}

        # Index recordings
        well_recordings_map: Dict[str, List[Dict[str, Any]]] = {}
        for rec in self.inspection.get("recordings", []):
            rec_id = rec["recording_id"]
            wid = rec["well_id"]
            timing = self.recording_timings.get(rec_id, {})
            split_name = self.well_to_split.get(wid, "other")
            dom_cls = int(timing.get("dominant_event_class", rec.get("folder_class") or 0))
            item = {
                "recording_id": rec_id,
                "well_id": wid,
                "split": split_name,
                "is_unseen_test": split_name == "test",
                "file_path": rec["file_path"],
                "relative_path": rec["relative_path"],
                "num_observations": rec["num_observations"],
                "duration_seconds": rec["duration_seconds"],
                "has_normal": rec["has_normal"],
                "transient_codes": rec["transient_codes"],
                "steady_event_codes": rec["steady_event_codes"],
                "mapped_classes": rec["mapped_classes"],
                "dominant_event_class": dom_cls,
                "dominant_event_name": class_names.get(dom_cls, f"Class {dom_cls}"),
                "has_abnormal_event": bool(timing.get("has_abnormal_event", dom_cls != 0)),
                "lead_time_eligible": bool(timing.get("lead_time_eligible", False)),
                "lead_time_reason": timing.get("lead_time_reason", ""),
                "event_start_time": timing.get("event_start_time"),
                "transient_start_time": timing.get("transient_start_time"),
            }
            self.recording_index[rec_id] = item
            well_recordings_map.setdefault(wid, []).append(item)

        # Build wells catalog sorted so unseen test wells with lead-time-eligible events are easy to find
        wells_out = []
        for w in self.inspection.get("wells_summary", []):
            wid = w["well_id"]
            split_name = self.well_to_split.get(wid, "other")
            recs = well_recordings_map.get(wid, [])
            lt_eligible_cnt = sum(1 for r in recs if r["lead_time_eligible"])
            abn_cnt = sum(1 for r in recs if r["has_abnormal_event"])
            ev_names = [class_names.get(int(c), f"Class {c}") for c in w["event_classes"]]
            wells_out.append(
                {
                    "well_id": wid,
                    "split": split_name,
                    "is_unseen_test": split_name == "test",
                    "num_recordings": len(recs),
                    "abnormal_recordings": abn_cnt,
                    "lead_time_eligible_recordings": lt_eligible_cnt,
                    "total_observations": w["total_observations"],
                    "total_duration_seconds": w["total_duration_seconds"],
                    "event_classes": w["event_classes"],
                    "event_names": ev_names,
                }
            )

        # Sort: unseen test wells first, then wells with lead-time eligible recordings, then well_id
        split_order = {"test": 0, "val": 1, "train": 2, "other": 3}
        wells_out.sort(
            key=lambda x: (
                split_order.get(x["split"], 9),
                -x["lead_time_eligible_recordings"],
                -x["abnormal_recordings"],
                x["well_id"],
            )
        )
        self.wells_catalog = wells_out

    def _require_ready(self) -> OilWellInferenceEngine:
        if self.engine is None:
            raise RuntimeError(
                self.startup_error
                or "Inference engine is not initialized. Please run `python run_pipeline.py` first."
            )
        return self.engine

    def get_health(self) -> Dict[str, Any]:
        ready = self.engine is not None
        return {
            "status": "ok" if ready else "degraded",
            "model_loaded": ready,
            "startup_error": self.startup_error,
            "model_family": "XGBoost (Extreme Gradient Boosting)",
            "dataset_name": self.config["dataset"]["name"],
            "dataset_version": self.config["dataset"]["version"],
            "num_wells": len(self.wells_catalog),
            "num_recordings": len(self.recording_index),
            "selected_sensors": self.engine.selected_sensors if self.engine else [],
            "disclaimer": self.config["severity"]["disclaimer"],
        }

    def get_config_public(self) -> Dict[str, Any]:
        return {
            "project": self.config["project"],
            "dataset": {
                "name": self.config["dataset"]["name"],
                "version": self.config["dataset"]["version"],
                "source_uci_url": self.config["dataset"]["source_uci_url"],
                "source_github_url": self.config["dataset"]["source_github_url"],
                "figshare_doi": f"https://doi.org/{self.config['dataset']['figshare_doi']}",
                "class_names": self.config["dataset"]["class_names"],
            },
            "windowing": self.config["windowing"],
            "early_warning": self.config["early_warning"],
            "severity": self.config["severity"],
            "replay": self.config["replay"],
        }

    def list_wells(self) -> List[Dict[str, Any]]:
        self._require_ready()
        return self.wells_catalog

    def list_recordings(
        self,
        well_id: Optional[str] = None,
        split: Optional[str] = None,
        only_lead_time_eligible: bool = False,
    ) -> List[Dict[str, Any]]:
        self._require_ready()
        recs = list(self.recording_index.values())
        if well_id:
            recs = [r for r in recs if r["well_id"] == well_id]
        if split:
            recs = [r for r in recs if r["split"] == split]
        if only_lead_time_eligible:
            recs = [r for r in recs if r["lead_time_eligible"]]

        split_order = {"test": 0, "val": 1, "train": 2, "other": 3}
        recs.sort(
            key=lambda x: (
                split_order.get(x["split"], 9),
                0 if x["lead_time_eligible"] else 1,
                0 if x["has_abnormal_event"] else 1,
                x["recording_id"],
            )
        )
        # Strip local filesystem path before returning to frontend
        return [{k: v for k, v in r.items() if k != "file_path"} for r in recs]

    def get_replay_data(self, recording_id: str) -> Dict[str, Any]:
        engine = self._require_ready()
        rec_meta = self.recording_index.get(recording_id)
        if not rec_meta:
            raise KeyError(f"Recording '{recording_id}' not found in dataset catalog.")

        data = engine.analyze_recording_for_replay(
            recording_id=rec_meta["recording_id"],
            well_id=rec_meta["well_id"],
            file_path=rec_meta["file_path"],
            split_name=rec_meta["split"],
        )
        # Exclude internal numpy array & raw filesystem path from JSON response
        return {k: v for k, v in data.items() if k not in ("_X_proc", "file_path")}

    def get_replay_explanation(self, recording_id: str, window_idx: int) -> Dict[str, Any]:
        engine = self._require_ready()
        rec_meta = self.recording_index.get(recording_id)
        if not rec_meta:
            raise KeyError(f"Recording '{recording_id}' not found in dataset catalog.")

        return engine.get_window_shap_explanation(
            recording_id=rec_meta["recording_id"],
            window_idx=window_idx,
            well_id=rec_meta["well_id"],
            file_path=rec_meta["file_path"],
            split_name=rec_meta["split"],
        )

    def get_validation_bundle(self) -> Dict[str, Any]:
        eval_summary = _load_json_safe(self.metrics_dir / "evaluation_summary.json")
        cross_well = _load_json_safe(self.metrics_dir / "cross_well_metrics.json")
        early_warning = _load_json_safe(self.metrics_dir / "early_warning_metrics.json")
        model_metadata = _load_json_safe(
            resolve_path(self.config["paths"]["metadata_dir"]) / "model_metadata.json"
        )
        if not eval_summary:
            raise FileNotFoundError(
                "Evaluation metrics not found. Run `python run_pipeline.py` to generate real evaluation outputs."
            )
        return {
            "evaluation_summary": eval_summary,
            "cross_well": cross_well,
            "early_warning": early_warning,
            "preprocessing": self.prep_config,
            "model_metadata": model_metadata,
        }

    def get_model_comparison(self) -> Dict[str, Any]:
        data = _load_json_safe(self.metrics_dir / "model_comparison.json")
        if not data:
            raise FileNotFoundError("Model comparison metrics not found. Run `python run_pipeline.py` first.")
        return data

    def get_global_shap(self) -> Dict[str, Any]:
        data = _load_json_safe(self.metrics_dir / "global_shap.json")
        if not data:
            raise FileNotFoundError("Global SHAP metrics not found. Run `python run_pipeline.py` first.")
        return data

    def get_error_analysis(self) -> Dict[str, Any]:
        data = _load_json_safe(self.metrics_dir / "error_analysis.json")
        if not data:
            raise FileNotFoundError("Error analysis results not found. Run `python run_pipeline.py` first.")
        return data

    def get_validation_report_markdown(self) -> Dict[str, str]:
        report_path = self.report_dir / "validation_report.md"
        if not report_path.exists():
            raise FileNotFoundError("Automated validation report not found. Run `python run_pipeline.py` first.")
        return {"markdown": report_path.read_text(encoding="utf-8")}

