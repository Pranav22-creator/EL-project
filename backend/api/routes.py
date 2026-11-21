"""FastAPI REST endpoints for the Oil-Well Early-Warning Dashboard."""

from __future__ import annotations

from typing import Optional

from fastapi import APIRouter, HTTPException, Query

from backend.services.monitoring_service import MonitoringService

router = APIRouter(prefix="/api", tags=["oil-well-monitoring"])

_service: Optional[MonitoringService] = None


def init_service() -> MonitoringService:
    global _service
    if _service is None:
        _service = MonitoringService()
    return _service


def get_service() -> MonitoringService:
    if _service is None:
        return init_service()
    return _service


@router.get("/health")
def health() -> dict:
    return get_service().get_health()


@router.get("/config")
def public_config() -> dict:
    return get_service().get_config_public()


@router.get("/wells")
def list_wells() -> dict:
    try:
        wells = get_service().list_wells()
        return {"count": len(wells), "wells": wells}
    except Exception as exc:
        raise HTTPException(status_code=503, detail=str(exc))


@router.get("/recordings")
def list_recordings(
    well_id: Optional[str] = Query(default=None),
    split: Optional[str] = Query(default=None),
    only_lead_time_eligible: bool = Query(default=False),
) -> dict:
    try:
        recs = get_service().list_recordings(
            well_id=well_id,
            split=split,
            only_lead_time_eligible=only_lead_time_eligible,
        )
        return {"count": len(recs), "recordings": recs}
    except Exception as exc:
        raise HTTPException(status_code=503, detail=str(exc))


@router.get("/replay/{recording_id}")
def get_replay(recording_id: str) -> dict:
    try:
        return get_service().get_replay_data(recording_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Failed to run replay inference: {exc}")


@router.get("/replay/{recording_id}/explain/{window_idx}")
def explain_replay_window(recording_id: str, window_idx: int) -> dict:
    try:
        return get_service().get_replay_explanation(recording_id, window_idx)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except IndexError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Failed to compute SHAP explanation: {exc}")


@router.get("/validation")
def get_validation() -> dict:
    try:
        return get_service().get_validation_bundle()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@router.get("/model-comparison")
def get_model_comparison() -> dict:
    try:
        return get_service().get_model_comparison()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@router.get("/explainability/global")
def get_global_shap() -> dict:
    try:
        return get_service().get_global_shap()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@router.get("/error-analysis")
def get_error_analysis() -> dict:
    try:
        return get_service().get_error_analysis()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@router.get("/report")
def get_report() -> dict:
    try:
        return get_service().get_validation_report_markdown()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))

