"""Tier 1 — FastAPI Inference Backend for Viral Content Intelligence."""

from __future__ import annotations

import logging
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from backend.model_service import ModelService
from backend.schemas import HealthResponse, PredictRequest, PredictResponse

logger = logging.getLogger("viral_api")
service = ModelService()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    try:
        service.load()
        logger.info(
            "Loaded model '%s' from %s (threshold=%.4f, calibrator=%s)",
            service.model_name,
            service.model_path,
            service.threshold,
            service.calibrator is not None,
        )
    except Exception:
        logger.exception("Failed to load model artifact during startup.")
    yield


app = FastAPI(
    title="Viral Content Intelligence API",
    description=(
        "Tầng 1 (Backend API) trong kiến trúc 2 tầng phục vụ dự đoán tiềm năng Viral Hit "
        "của video YouTube trước thời điểm phát hành kèm giải thích TreeSHAP."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/", tags=["System"])
def root() -> dict[str, str]:
    """Basic API index pointing to health check and interactive docs."""
    return {
        "service": "Viral Content Intelligence API",
        "architecture": "2-Tier (FastAPI Backend + Frontend UI)",
        "health": "/health",
        "predict": "/predict",
        "docs": "/docs",
    }


@app.get("/health", response_model=HealthResponse, tags=["System"])
def health_check() -> HealthResponse:
    """Kiểm tra trạng thái hoạt động của server và mô hình đã nạp."""
    return HealthResponse(
        status="ok" if service.is_loaded else "degraded",
        model_loaded=service.is_loaded,
        model_name=service.model_name,
        model_path=str(service.model_path.name),
        threshold=round(service.threshold, 4),
        calibrator_loaded=service.calibrator is not None,
        uptime_sec=round(time.time() - service.started_at, 1),
    )


@app.post("/predict", response_model=PredictResponse, tags=["Inference"])
def predict_viral(payload: PredictRequest) -> PredictResponse:
    """Dự đoán xác suất Viral Hit, độ tin cậy và top đặc trưng đóng góp (TreeSHAP)."""
    if not service.is_loaded:
        raise HTTPException(
            status_code=503,
            detail="Mô hình chưa sẵn sàng trên server. Kiểm tra backend/model/best_model.joblib.",
        )
    try:
        return service.predict(payload)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Prediction error")
        raise HTTPException(status_code=500, detail=f"Lỗi suy luận mô hình: {exc}") from exc
