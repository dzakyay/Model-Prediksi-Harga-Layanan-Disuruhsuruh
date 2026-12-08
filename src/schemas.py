"""
Skema Request & Response Pydantic untuk REST API Smart Pricing Predictor V2 (2-Layer).
"""

from typing import Any, Dict, List, Optional, Union
from pydantic import BaseModel, ConfigDict, Field, field_validator


class _BaseDeliveryRequest(BaseModel):
    pickup_location: str = Field(..., min_length=2, description="Kecamatan penjemputan di Samarinda")
    delivery_location: str = Field(..., min_length=2, description="Kecamatan tujuan di Samarinda")
    distance_km: float = Field(..., ge=0.0, le=200.0, description="Jarak rute berkendara (km) dari backend/OSRM")
    additional_stops: int = Field(0, ge=0, le=20, description="Jumlah titik singgah tambahan")
    item_condition: str = Field("standard", description="Kondisi barang ('standard' atau 'heavy')")
    is_night_order: Optional[Union[int, bool]] = Field(
        None,
        description="Status order malam pukul 22.00-06.00 (0 atau 1; otomatis dideteksi jika kosong)",
    )
    alpha: Optional[float] = Field(
        None,
        gt=0.0,
        le=1.5,
        description="Opsional bobot redaman Layer 2 (default 1.0 sesuai konfigurasi layanan)",
    )

    @field_validator("is_night_order")
    @classmethod
    def validate_night_flag(cls, v):
        if v is None:
            return None
        if isinstance(v, bool):
            return int(v)
        if v not in (0, 1):
            raise ValueError("is_night_order harus bernilai 0, 1, atau boolean.")
        return v


class MotorOrderRequest(_BaseDeliveryRequest):
    urgency_level: str = Field("reguler", description="Tingkat urgensi ('reguler' atau 'urgent')")

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "pickup_location": "Samarinda Ulu",
                "delivery_location": "Samarinda Ilir",
                "distance_km": 6.8,
                "additional_stops": 1,
                "urgency_level": "urgent",
                "item_condition": "heavy",
                "is_night_order": 1,
            }
        }
    )


class MobilOrderRequest(_BaseDeliveryRequest):
    urgency_level: str = Field("normal", description="Tingkat urgensi ('normal' atau 'urgent')")

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "pickup_location": "Samarinda Kota",
                "delivery_location": "Samarinda Utara",
                "distance_km": 10.5,
                "additional_stops": 1,
                "urgency_level": "urgent",
                "item_condition": "heavy",
                "is_night_order": 0,
            }
        }
    )


class TitipBeliOrderRequest(BaseModel):
    shopping_location: Optional[str] = Field(
        None,
        description="Opsional lokasi belanja di Samarinda (boleh kosong/null di awal jika dipilih mitra saat order berjalan)",
    )
    item_count: int = Field(..., ge=1, le=100, description="Jumlah barang titipan")
    store_count: int = Field(1, ge=1, le=20, description="Jumlah toko yang dikunjungi")
    difficulty_item: str = Field(
        "sederhana",
        description="Tingkat kesulitan barang ('sederhana', 'sedang/banyak', 'sulit/khusus')",
    )
    difficulty_level: str = Field(
        "sederhana",
        description="Kompleksitas pesanan ('sederhana' atau 'kompleks')",
    )
    distance_km: float = Field(..., ge=0.0, le=200.0, description="Jarak rute belanja ke customer (km)")
    alpha: Optional[float] = Field(
        None,
        gt=0.0,
        le=1.5,
        description="Opsional bobot redaman Layer 2 (default 1.0)",
    )

    @field_validator("shopping_location")
    @classmethod
    def normalize_empty_shopping_location(cls, v):
        if v is None:
            return None
        stripped = v.strip()
        return stripped if stripped else None

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "shopping_location": None,
                "item_count": 9,
                "store_count": 2,
                "difficulty_item": "sulit/khusus",
                "difficulty_level": "kompleks",
                "distance_km": 5.2,
            }
        }
    )


class PredictionResponse(BaseModel):
    status: str = "success"
    service: str
    architecture: str
    layer1_base_price: int
    layer1_breakdown: Dict[str, int]
    layer2_raw_delta_rp: float
    layer2_delta_rp: int
    layer2_alpha: float
    layer2_guardrail_rp: List[Union[int, float]]
    layer2_share_pct: float
    raw_total_price: float
    recommended_price: int
    round_unit: int
    warnings: List[str]


class ErrorResponse(BaseModel):
    status: str = "error"
    error_code: str
    message: str
    details: Optional[Any] = None
