"""
Simple Monitoring Service for the FastAPI Backend.

WHAT IT DOES:
  Loads the saved XGBoost model, recording catalog, and real evaluation summary once
  when the server starts, then serves wells, recordings, live real-data replay,
  Top-3 SHAP explanations, and evaluation metrics to the 4-page React dashboard.

WHY IT IS REQUIRED:
  Keeps the FastAPI endpoints tiny and ensures the model is NEVER retrained on startup.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

from ml.dataset import load_config, resolve_path
from ml.inference import OilWellInferenceEngine

logger = logging.getLogger("backend.service")


def _read_json(path: Path) -> Any:
    if not path.exists():
        return None
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


class MonitoringService:
    """Single lightweight service backing all FastAPI routes."""

    def __init__(self, config_path: str | None = None):
        self.config = load_config(config_path)
        self.raw_dir = resolve_path(self.config["dataset"]["raw_dir"])
        self.processed_dir = resolve_path(self.config["dataset"]["processed_dir"])
        self.metrics_dir = resolve_path(self.config["paths"]["metrics_dir"])
        self.engine: Optional[OilWellInferenceEngine] = None
        self.startup_error: Optional[str] = None
        self.recordings_by_id: Dict[str, Dict[str, Any]] = {}
        self.wells_list: List[Dict[str, Any]] = []
        self._init()

    def _init(self) -> None:
        try:
            self.engine = OilWellInferenceEngine(self.config)
            catalog = _read_json(self.processed_dir / "recording_catalog.json") or []
            well_map: Dict[str, Dict[str, Any]] = {}

            for rec in catalog:
                rid = rec["recording_id"]
                wid = rec["well_id"]
                self.recordings_by_id[rid] = rec
                w = well_map.setdefault(
                    wid,
                    {
                        "well_id": wid,
                        "split": rec.get("split", "other"),
                        "num_recordings": 0,
                        "abnormal_recordings": 0,
                        "lead_time_recordings": 0,
                    },
                )
                w["num_recordings"] += 1
                if rec.get("has_abnormal_event"):
                    w["abnormal_recordings"] += 1
                if rec.get("lead_time_eligible"):
                    w["lead_time_recordings"] += 1

            # Sort unseen test wells with lead-time-eligible recordings first for easy demo selection
            split_rank = {"test": 0, "train": 1, "other": 2}
            self.wells_list = sorted(
                well_map.values(),
                key=lambda x: (
                    split_rank.get(x["split"], 9),
                    -x["lead_time_recordings"],
                    -x["abnormal_recordings"],
                    x["well_id"],
                ),
            )
            logger.info("Backend ready: %d wells, %d recordings indexed.", len(self.wells_list), len(self.recordings_by_id))
        except Exception as exc:
            self.startup_error = str(exc)
            logger.error("Backend initialization error: %s", exc)

    def _require_engine(self) -> OilWellInferenceEngine:
        if self.engine is None:
            raise RuntimeError(self.startup_error or "Model not loaded. Run `python run_pipeline.py` first.")
        return self.engine

    def health(self) -> Dict[str, Any]:
        ready = self.engine is not None
        alg = (
            getattr(self.engine.model, "algorithm_name", "Two-Stage Hierarchical LightGBM + XGBoost")
            if ready and self.engine is not None
            else "Two-Stage Hierarchical LightGBM + XGBoost"
        )
        return {
            "status": "ok" if ready else "degraded",
            "model_loaded": ready,
            "startup_error": self.startup_error,
            "algorithm": alg,
            "dataset_name": self.config["dataset"]["name"],
            "dataset_version": self.config["dataset"]["version"],
            "num_wells": len(self.wells_list),
            "num_recordings": len(self.recordings_by_id),
            "disclaimer": self.config["severity"]["disclaimer"],
        }

    def list_wells(self) -> List[Dict[str, Any]]:
        self._require_engine()
        return self.wells_list

    def list_recordings(self, well_id: Optional[str] = None) -> List[Dict[str, Any]]:
        self._require_engine()
        if well_id is not None:
            known_wells = {w["well_id"] for w in self.wells_list}
            if well_id not in known_wells:
                raise KeyError(f"Oil well '{well_id}' not found in dataset.")
        recs = list(self.recordings_by_id.values())
        if well_id:
            recs = [r for r in recs if r["well_id"] == well_id]
        recs.sort(
            key=lambda x: (
                0 if x.get("lead_time_eligible") else 1,
                0 if x.get("has_abnormal_event") else 1,
                x["recording_id"],
            )
        )
        return [{k: v for k, v in r.items() if k != "file_path"} for r in recs]

    def _resolve_file_path(self, rec: Dict[str, Any]) -> str:
        rel_path = rec.get("relative_path", "")
        if rel_path:
            candidate = self.raw_dir / rel_path
            if candidate.exists():
                return str(candidate)
        orig_path = rec.get("file_path", "")
        if orig_path and Path(orig_path).exists():
            return orig_path
        raise FileNotFoundError(
            f"Raw 3W parquet file not found locally ({rel_path or orig_path}). "
            "Run `python run_pipeline.py` to download 3W Dataset 2.0.0 into data/raw/."
        )

    def replay(self, recording_id: str) -> Dict[str, Any]:
        engine = self._require_engine()
        rec = self.recordings_by_id.get(recording_id)
        if not rec:
            raise KeyError(f"Recording '{recording_id}' not found.")
        file_path = self._resolve_file_path(rec)
        data = engine.replay_recording(
            recording_id=rec["recording_id"],
            well_id=rec["well_id"],
            file_path=file_path,
            split_name=rec.get("split", "other"),
        )
        return {k: v for k, v in data.items() if k != "_X_proc"}

    def explain(self, recording_id: str, window_idx: int) -> Dict[str, Any]:
        engine = self._require_engine()
        rec = self.recordings_by_id.get(recording_id)
        if not rec:
            raise KeyError(f"Recording '{recording_id}' not found.")
        file_path = self._resolve_file_path(rec)
        return engine.explain_replay_window(
            recording_id=rec["recording_id"],
            window_idx=window_idx,
            well_id=rec["well_id"],
            file_path=file_path,
            split_name=rec.get("split", "other"),
        )

    def performance(self) -> Dict[str, Any]:
        summary = _read_json(self.metrics_dir / "evaluation_summary.json")
        if not summary:
            raise FileNotFoundError("Evaluation metrics not found. Run `python run_pipeline.py` first.")
        return summary
