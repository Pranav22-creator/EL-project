"""
Simple FastAPI Application for the Explainable Oil-Well Monitoring Dashboard.

Endpoints (6 clean routes):
  - GET /api/health
  - GET /api/wells
  - GET /api/recordings?well_id=...
  - GET /api/replay/{recording_id}
  - GET /api/replay/{recording_id}/explain/{window_idx}
  - GET /api/performance
"""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from typing import Optional

from fastapi import FastAPI, HTTPException, Path as FastAPIPath, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from backend.service import MonitoringService
from ml.dataset import load_config, resolve_path

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")

_service: Optional[MonitoringService] = None


def get_service() -> MonitoringService:
    global _service
    if _service is None:
        _service = MonitoringService()
    return _service


@asynccontextmanager
async def lifespan(app: FastAPI):
    get_service()
    yield


config = load_config()
app = FastAPI(
    title="Explainable Oil-Well Early-Warning API",
    description="XGBoost + SHAP oil-well abnormal event detection, risk scoring, and real 3W replay.",
    version=config["project"]["version"],
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=config.get("api", {}).get("cors_origins", ["http://localhost:5173", "http://127.0.0.1:5173"]),
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

figures_dir = resolve_path(config["paths"]["figures_dir"])
figures_dir.mkdir(parents=True, exist_ok=True)
app.mount("/api/figures", StaticFiles(directory=str(figures_dir)), name="figures")


@app.get("/")
def root() -> dict:
    return {"project": config["project"]["name"], "health": "/api/health", "docs": "/docs"}


@app.get("/api/health")
def health() -> dict:
    return get_service().health()


@app.get("/api/wells")
def wells() -> dict:
    try:
        items = get_service().list_wells()
        return {"count": len(items), "wells": items}
    except Exception as exc:
        raise HTTPException(status_code=503, detail=str(exc))


@app.get("/api/recordings")
def recordings(well_id: Optional[str] = Query(default=None)) -> dict:
    try:
        items = get_service().list_recordings(well_id=well_id)
        return {"count": len(items), "recordings": items}
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=503, detail=str(exc))


@app.get("/api/replay/{recording_id}")
def replay(recording_id: str) -> dict:
    try:
        return get_service().replay(recording_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=f"Dataset recording file missing on disk: {exc}")
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.get("/api/replay/{recording_id}/explain/{window_idx}")
def explain(
    recording_id: str,
    window_idx: int = FastAPIPath(..., ge=0, description="Zero-based replay window index"),
) -> dict:
    try:
        return get_service().explain(recording_id, window_idx)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=f"Dataset recording file missing on disk: {exc}")
    except IndexError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.get("/api/performance")
def performance() -> dict:
    try:
        return get_service().performance()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


if __name__ == "__main__":
    import uvicorn

    api_cfg = config.get("api", {})
    uvicorn.run("backend.main:app", host=api_cfg.get("host", "127.0.0.1"), port=int(api_cfg.get("port", 8000)))
