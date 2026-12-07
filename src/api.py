"""
REST API Serving (FastAPI) untuk Smart Pricing Predictor V2 (Arsitektur 2-Layer).
Menyediakan dokumentasi interaktif Swagger UI (/docs) & OpenAPI (/openapi.json),
validasi Pydantic, pre-loading model di memori, serta penanganan error terstruktur.

Menjalankan server lokal:
    uvicorn src.api:app --host 0.0.0.0 --port 8000 --reload
"""

import os
from contextlib import asynccontextmanager
from typing import Any, Dict, Type

from fastapi import Body, FastAPI, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ValidationError

from src.config import EXCLUDED_SERVICES, SERVICE_CONFIGS, get_service_config
from src.predict import PricePredictorV2
from src.schemas import (
    ErrorResponse,
    MobilOrderRequest,
    MotorOrderRequest,
    PredictionResponse,
    TitipBeliOrderRequest,
)

SERVICE_SCHEMA_MAP: Dict[str, Type[BaseModel]] = {
    "antar_barang_motor": MotorOrderRequest,
    "antar_barang_mobil": MobilOrderRequest,
    "titip_beli": TitipBeliOrderRequest,
}


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Pre-load seluruh artefak .joblib Layer 2 saat startup agar bebas cold-start."""
    for s_key in SERVICE_CONFIGS:
        try:
            PricePredictorV2.get_model(s_key)
        except FileNotFoundError:
            pass
    yield


app = FastAPI(
    title="Smart Pricing Predictor API V2 (2-Layer) — UMKM disuruhsuruh",
    description=(
        "REST API prediksi tarif layanan UMKM *disuruhsuruh* Samarinda berbasis "
        "**Arsitektur 2-Layer Aditif Terbatas** (Layer 1 Harga Awal SOP + Layer 2 Faktor Penambah ML). "
        "Mencakup 3 layanan aktif (`antar_barang_motor`, `antar_barang_mobil`, `titip_beli`)."
    ),
    version="2.0.0",
    lifespan=lifespan,
    responses={
        400: {"model": ErrorResponse, "description": "Layanan dikecualikan / permintaan tidak valid"},
        404: {"model": ErrorResponse, "description": "Layanan tidak ditemukan"},
        422: {"model": ErrorResponse, "description": "Validasi payload input gagal"},
        503: {"model": ErrorResponse, "description": "Artefak model belum tersedia"},
    },
)

# CORS untuk komunikasi dengan Backend Express.js / Frontend internal
# Di production dapat diset lewat env ALLOWED_ORIGINS (dipisah koma)
_raw_origins = os.getenv("ALLOWED_ORIGINS", "*").strip()
_allowed_origins = ["*"] if _raw_origins == "*" else [o.strip() for o in _raw_origins.split(",") if o.strip()]

app.add_middleware(
    CORSMiddleware,
    allow_origins=_allowed_origins,
    allow_credentials=_allowed_origins != ["*"],
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(_request: Request, exc: RequestValidationError):
    formatted_errors = [
        {
            "field": ".".join(str(loc) for loc in err.get("loc", []) if loc != "body"),
            "message": err.get("msg", "Input tidak valid"),
            "type": err.get("type", "value_error"),
        }
        for err in exc.errors()
    ]
    return JSONResponse(
        status_code=422,
        content={
            "status": "error",
            "error_code": "INVALID_INPUT",
            "message": "Input pesanan tidak valid. Periksa kembali field yang dikirim.",
            "details": formatted_errors,
        },
    )


@app.exception_handler(ValueError)
async def value_error_handler(_request: Request, exc: ValueError):
    return JSONResponse(
        status_code=status.HTTP_400_BAD_REQUEST,
        content={
            "status": "error",
            "error_code": "SERVICE_EXCLUDED_OR_INVALID",
            "message": str(exc),
            "details": None,
        },
    )


@app.exception_handler(KeyError)
async def key_error_handler(_request: Request, exc: KeyError):
    return JSONResponse(
        status_code=status.HTTP_404_NOT_FOUND,
        content={
            "status": "error",
            "error_code": "SERVICE_NOT_FOUND",
            "message": str(exc.args[0]) if exc.args else "Layanan tidak ditemukan.",
            "details": {"available_services": list(SERVICE_CONFIGS.keys())},
        },
    )


@app.exception_handler(FileNotFoundError)
async def model_missing_handler(_request: Request, exc: FileNotFoundError):
    return JSONResponse(
        status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
        content={
            "status": "error",
            "error_code": "MODEL_UNAVAILABLE",
            "message": str(exc),
            "details": None,
        },
    )


@app.exception_handler(Exception)
async def generic_exception_handler(_request: Request, _exc: Exception):
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={
            "status": "error",
            "error_code": "INTERNAL_SERVER_ERROR",
            "message": "Terjadi kesalahan internal pada layanan AI. Backend dapat menggunakan fallback SOP.",
            "details": None,
        },
    )


def _run_prediction(service_key: str, payload_model: BaseModel) -> PredictionResponse:
    raw_dict = payload_model.model_dump()
    alpha = raw_dict.pop("alpha", None)
    result = PricePredictorV2.predict(service_key, raw_dict, alpha=alpha)
    return PredictionResponse(status="success", **result)


@app.get("/", tags=["Health"])
def root():
    return {
        "service": "Smart Pricing Predictor API V2 (2-Layer)",
        "status": "running",
        "docs_url": "/docs",
        "health_url": "/api/v1/health",
    }


@app.get("/api/v1/health", tags=["Health"])
def health_check():
    loaded = {}
    for s_key in SERVICE_CONFIGS:
        try:
            PricePredictorV2.get_model(s_key)
            loaded[s_key] = "ready"
        except FileNotFoundError:
            loaded[s_key] = "missing"

    return {
        "status": "healthy" if all(v == "ready" for v in loaded.values()) else "degraded",
        "architecture": "2-Layer Additive Bounded (SOP Base + ML Delta)",
        "models": loaded,
        "excluded_services": EXCLUDED_SERVICES,
    }


@app.get("/api/v1/services", tags=["Metadata"])
def list_services():
    services_info = {}
    for s_key, cfg in SERVICE_CONFIGS.items():
        services_info[s_key] = {
            "name": cfg["name"],
            "layer1_features": cfg["layer1_features"],
            "layer2_features": {
                "numeric": cfg["layer2_numeric_features"],
                "categorical": cfg["layer2_categorical_features"],
            },
            "guardrail": {
                "alpha": cfg["layer2_alpha"],
                "min_cap_rp": cfg["layer2_min_cap"],
                "max_cap_rp": cfg["layer2_max_cap"],
                "min_total_price_rp": cfg["min_total_price"],
                "round_unit_rp": cfg["round_unit"],
            },
            "business_notes": cfg["business_notes"],
        }
    return {
        "active_services": services_info,
        "excluded_services": EXCLUDED_SERVICES,
    }


@app.post(
    "/api/v1/predict/antar_barang_motor",
    response_model=PredictionResponse,
    tags=["Predictions"],
    summary="Prediksi Tarif 2-Layer Antar Barang (Motor)",
)
def predict_motor(payload: MotorOrderRequest):
    return _run_prediction("antar_barang_motor", payload)


@app.post(
    "/api/v1/predict/antar_barang_mobil",
    response_model=PredictionResponse,
    tags=["Predictions"],
    summary="Prediksi Tarif 2-Layer Antar Barang (Mobil / Pickup)",
)
def predict_mobil(payload: MobilOrderRequest):
    return _run_prediction("antar_barang_mobil", payload)


@app.post(
    "/api/v1/predict/titip_beli",
    response_model=PredictionResponse,
    tags=["Predictions"],
    summary="Prediksi Tarif 2-Layer Titip Beli",
)
def predict_titip_beli(payload: TitipBeliOrderRequest):
    return _run_prediction("titip_beli", payload)


@app.post(
    "/api/v1/predict/{service_key}",
    response_model=PredictionResponse,
    tags=["Predictions"],
    summary="Endpoint Dinamis Prediksi Tarif 2-Layer",
)
def predict_dynamic(service_key: str, payload: Dict[str, Any] = Body(...)):
    get_service_config(service_key)  # Memastikan cleaning (400) & unknown key (404) ditangani konsisten
    schema_cls = SERVICE_SCHEMA_MAP[service_key]
    try:
        validated = schema_cls(**payload)
    except ValidationError as exc:
        raise RequestValidationError(exc.errors()) from exc
    return _run_prediction(service_key, validated)
