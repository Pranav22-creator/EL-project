"""
FastAPI Application Entry Point for:
"Explainable Machine Learning-Based Early Detection and Severity Assessment
 of Abnormal Events in Oil Wells"
"""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from backend.api.routes import init_service, router
from ml.config_loader import load_config, resolve_path

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("backend.main")


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Loading saved XGBoost model, preprocessor, and SHAP explainer (no retraining)...")
    init_service()
    yield


config = load_config()
app = FastAPI(
    title="Oil-Well Explainable Early-Warning & Severity Assessment API",
    description=(
        "XGBoost + SHAP early-warning, severity/risk index, and real 3W Dataset 2.0.0 "
        "replay API. Model-Derived Risk Index — Not an Operational Safety Threshold."
    ),
    version=config["project"]["version"],
    lifespan=lifespan,
)

cors_origins = config.get("api", {}).get(
    "cors_origins",
    ["http://localhost:5173", "http://127.0.0.1:5173"],
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(router)

# Serve generated evaluation figures
figures_dir = resolve_path(config["paths"]["figures_dir"])
figures_dir.mkdir(parents=True, exist_ok=True)
app.mount("/api/figures", StaticFiles(directory=str(figures_dir)), name="figures")


@app.get("/")
def root() -> dict:
    return {
        "project": config["project"]["name"],
        "api_docs": "/docs",
        "health": "/api/health",
    }


if __name__ == "__main__":
    import uvicorn

    api_cfg = config.get("api", {})
    uvicorn.run(
        "backend.main:app",
        host=api_cfg.get("host", "127.0.0.1"),
        port=int(api_cfg.get("port", 8000)),
        reload=False,
    )

