"""
Modul Inferensi & Estimasi Harga 2-Layer (FastAPI/Backend Ready).

Alur 4 Tahap:
1. Input User (Frontend): lokasi, additional_stops, urgency_level, item_condition, dll.
2. Hitung Otomatis (Backend): distance_km (OSRM), is_night_order (22.00-06.00).
3. Layer 1 (SOP Deterministik, Tanpa ML): layer1_base_price.
4. Layer 2 (Model ML Aditif Terbatas): layer2_delta_rp -> Total = Layer 1 + Layer 2.
"""

import os
import joblib
import numpy as np
import pandas as pd
from datetime import datetime
from typing import Union, Dict, List, Optional

from src.config import get_service_config
from src.layer1_sop import compute_layer1_breakdown, compute_layer1_series
from src.models import apply_layer2_guardrail


CANONICAL_LOCATIONS = {
    loc.lower(): loc
    for loc in [
        "Loa Janan Ilir",
        "Palaran",
        "Samarinda Ilir",
        "Samarinda Kota",
        "Samarinda Seberang",
        "Samarinda Ulu",
        "Samarinda Utara",
        "Sambutan",
        "Sungai Kunjang",
        "Sungai Pinang",
    ]
}

CANONICAL_SHOPPING_LOCATIONS = {
    loc.lower(): loc
    for loc in [
        "Alfamidi",
        "Apotek",
        "Indomaret",
        "Mall Lembuswana",
        "Pasar Pagi",
        "Pasar Segiri",
        "Supermarket Hypermart",
        "Toko Bangunan Samarinda",
        "Toko Perlengkapan Rumah",
    ]
}

TRAINING_RANGES = {
    "antar_barang_motor": {"distance_km": (0.82, 30.7), "additional_stops": (0, 2)},
    "antar_barang_mobil": {"distance_km": (0.82, 37.87), "additional_stops": (0, 3)},
    "titip_beli": {"distance_km": (1.17, 12.42), "item_count": (1, 15), "store_count": (1, 3)},
}


class PricePredictorV2:
    """Engine inferensi arsitektur 2-Layer untuk UMKM disuruhsuruh."""

    _loaded_models = {}

    @classmethod
    def get_model(cls, service_key: str):
        """Memuat pipeline Layer 2 (.joblib) dengan in-memory caching."""
        if service_key not in cls._loaded_models:
            config = get_service_config(service_key)
            model_path = config["model_path"]
            if not os.path.exists(model_path):
                raise FileNotFoundError(
                    f"Model Layer 2 untuk '{service_key}' tidak ditemukan di {model_path}. "
                    f"Jalankan: python -m src.train --service {service_key}"
                )
            cls._loaded_models[service_key] = joblib.load(model_path)
        return cls._loaded_models[service_key]

    @staticmethod
    def is_night_hour(dt: Optional[datetime] = None) -> int:
        """Helper backend untuk menentukan is_night_order (22.00 - 06.00)."""
        current = dt or datetime.now()
        return 1 if (current.hour >= 22 or current.hour < 6) else 0

    @staticmethod
    def _to_int_flag(val) -> int:
        if val is None or pd.isna(val):
            return 0
        if isinstance(val, bool):
            return int(val)
        if isinstance(val, str):
            v = val.strip().lower()
            if v in ("1", "true", "ya", "yes"):
                return 1
            if v in ("0", "false", "tidak", "no", ""):
                return 0
        return int(float(val))

    @staticmethod
    def _map_canonical(series: pd.Series, mapping: dict) -> pd.Series:
        def _convert(v):
            if v is None or pd.isna(v):
                return np.nan
            key = str(v).strip().lower()
            return mapping.get(key, str(v).strip())

        return series.apply(_convert)

    @classmethod
    def _normalize_inputs(cls, service_key: str, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()

        if "distance_km" in df.columns:
            df["distance_km"] = pd.to_numeric(df["distance_km"], errors="coerce").fillna(0.0)

        for col in ("additional_stops", "item_count", "store_count"):
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce")
                if col == "additional_stops":
                    df[col] = df[col].fillna(0).astype(int)

        if "is_night_order" in df.columns:
            df["is_night_order"] = df["is_night_order"].apply(cls._to_int_flag).astype(int)
        elif service_key in ("antar_barang_motor", "antar_barang_mobil"):
            df["is_night_order"] = cls.is_night_hour()

        for loc_col in ("pickup_location", "delivery_location"):
            if loc_col in df.columns:
                df[loc_col] = cls._map_canonical(df[loc_col], CANONICAL_LOCATIONS)

        if "shopping_location" in df.columns:
            df["shopping_location"] = cls._map_canonical(
                df["shopping_location"], CANONICAL_SHOPPING_LOCATIONS
            )

        if "item_condition" in df.columns:
            df["item_condition"] = cls._map_canonical(
                df["item_condition"],
                {
                    "normal": "standard",
                    "standard": "standard",
                    "standar": "standard",
                    "heavy": "heavy",
                    "berat": "heavy",
                },
            )

        if "urgency_level" in df.columns:
            if service_key == "antar_barang_motor":
                df["urgency_level"] = cls._map_canonical(
                    df["urgency_level"],
                    {
                        "normal": "reguler",
                        "reguler": "reguler",
                        "standar": "reguler",
                        "urgent": "urgent",
                        "cepat": "urgent",
                        "kilat": "urgent",
                    },
                )
            elif service_key == "antar_barang_mobil":
                df["urgency_level"] = cls._map_canonical(
                    df["urgency_level"],
                    {
                        "normal": "normal",
                        "reguler": "normal",
                        "standar": "normal",
                        "urgent": "urgent",
                        "cepat": "urgent",
                        "kilat": "urgent",
                    },
                )

        if service_key == "titip_beli":
            if "difficulty_item" in df.columns:
                df["difficulty_item"] = cls._map_canonical(
                    df["difficulty_item"],
                    {
                        "sederhana": "sederhana",
                        "mudah": "sederhana",
                        "sedang/banyak": "sedang/banyak",
                        "sedang": "sedang/banyak",
                        "banyak": "sedang/banyak",
                        "sulit/khusus": "sulit/khusus",
                        "sulit": "sulit/khusus",
                        "khusus": "sulit/khusus",
                    },
                )
            if "difficulty_level" in df.columns:
                df["difficulty_level"] = cls._map_canonical(
                    df["difficulty_level"],
                    {
                        "sederhana": "sederhana",
                        "ringan": "sederhana",
                        "kompleks": "kompleks",
                        "berat": "kompleks",
                    },
                )

        return df

    @classmethod
    def _check_warnings(
        cls, service_key: str, row: pd.Series, raw_delta: float, bounded_delta: float
    ) -> List[str]:
        warnings = []
        bounds = TRAINING_RANGES.get(service_key, {})
        for col, (min_v, max_v) in bounds.items():
            if col == "distance_km":
                continue  # Layer 1 SOP mengekstrapolasi jarak secara linear tanpa batas
            if col in row and pd.notna(row[col]):
                val = float(row[col])
                if val < min_v or val > max_v:
                    warnings.append(
                        f"Nilai '{col}' ({val}) di luar rentang data latih [{min_v}, {max_v}]."
                    )
        if abs(raw_delta - bounded_delta) > 1.0:
            warnings.append(
                f"Guardrail Layer 2 aktif: prediksi mentah Rp {raw_delta:,.0f} dibatasi menjadi Rp {bounded_delta:,.0f}."
            )
        return warnings

    @classmethod
    def predict(
        cls,
        service_key: str,
        data: Union[Dict, List[Dict], pd.DataFrame],
        alpha: Optional[float] = None,
    ) -> dict:
        """
        Memprediksi harga dengan arsitektur 2-Layer Aditif Terbatas:
        Total = Layer 1 (SOP Deterministik) + clip(alpha * Layer 2 ML Delta, min_cap, max_cap).
        """
        config = get_service_config(service_key)
        model = cls.get_model(service_key)

        round_unit = config["round_unit"]
        min_total = config["min_total_price"]
        min_cap = config["layer2_min_cap"]
        max_cap = config["layer2_max_cap"]
        used_alpha = config["layer2_alpha"] if alpha is None else float(alpha)
        layer2_cols = config["layer2_numeric_features"] + config["layer2_categorical_features"]

        if isinstance(data, dict):
            df = pd.DataFrame([data])
            single_item = True
        elif isinstance(data, list):
            df = pd.DataFrame(data)
            single_item = False
        else:
            df = data.copy()
            single_item = len(df) == 1

        df = cls._normalize_inputs(service_key, df)

        # Pastikan seluruh kolom Layer 2 tersedia (misal shopping_location yang dikosongkan)
        for col in layer2_cols:
            if col not in df.columns:
                df[col] = np.nan

        # Tahap 3: Layer 1 Harga Awal (Deterministik SOP, Tanpa ML)
        layer1_prices = compute_layer1_series(service_key, df)

        # Tahap 4: Layer 2 Model ML (Faktor Penambah Aditif Terbatas)
        raw_deltas = model.predict(df[layer2_cols])
        bounded_deltas = apply_layer2_guardrail(raw_deltas, min_cap, max_cap, alpha=used_alpha)

        raw_totals = layer1_prices + bounded_deltas
        rounded_totals = np.round(raw_totals / round_unit) * round_unit
        rounded_totals = np.maximum(min_total, rounded_totals).astype(int)

        if single_item:
            row = df.iloc[0]
            l1_bd = compute_layer1_breakdown(service_key, row)
            rec_price = int(rounded_totals[0])
            l1_val = int(l1_bd["layer1_base_price"])
            l2_val = int(rec_price - l1_val)
            l2_share = round((l2_val / rec_price * 100.0) if rec_price > 0 else 0.0, 2)

            return {
                "service": config["name"],
                "architecture": "2-Layer Additive Bounded",
                "layer1_base_price": l1_val,
                "layer1_breakdown": l1_bd,
                "layer2_raw_delta_rp": round(float(raw_deltas[0]), 2),
                "layer2_delta_rp": l2_val,
                "layer2_alpha": used_alpha,
                "layer2_guardrail_rp": [min_cap, max_cap],
                "layer2_share_pct": l2_share,
                "raw_total_price": float(raw_totals[0]),
                "recommended_price": rec_price,
                "round_unit": round_unit,
                "warnings": cls._check_warnings(
                    service_key, row, float(raw_deltas[0]) * used_alpha, float(bounded_deltas[0])
                ),
            }

        results = []
        for i in range(len(df)):
            row = df.iloc[i]
            l1_bd = compute_layer1_breakdown(service_key, row)
            rec_price = int(rounded_totals[i])
            l1_val = int(l1_bd["layer1_base_price"])
            l2_val = int(rec_price - l1_val)
            l2_share = round((l2_val / rec_price * 100.0) if rec_price > 0 else 0.0, 2)
            results.append({
                "layer1_base_price": l1_val,
                "layer1_breakdown": l1_bd,
                "layer2_raw_delta_rp": round(float(raw_deltas[i]), 2),
                "layer2_delta_rp": l2_val,
                "layer2_share_pct": l2_share,
                "recommended_price": rec_price,
                "warnings": cls._check_warnings(
                    service_key, row, float(raw_deltas[i]) * used_alpha, float(bounded_deltas[i])
                ),
            })

        return {
            "service": config["name"],
            "architecture": "2-Layer Additive Bounded",
            "layer2_alpha": used_alpha,
            "layer2_guardrail_rp": [min_cap, max_cap],
            "recommended_prices": rounded_totals.tolist(),
            "details": results,
        }


# Alias untuk kompatibilitas backward dengan pemanggil lama
PricePredictor = PricePredictorV2
