"""
Konfigurasi Skema dan Guardrail Arsitektur 2-Layer (Smart Pricing Predictor V2).
Single Source of Truth untuk seluruh modul dan notebook 2-Layer.

Catatan Arsitektur:
- Hanya mencakup 3 layanan: antar_barang_motor, antar_barang_mobil, titip_beli.
- Layanan 'cleaning' dikeluarkan dari pemodelan ML karena terlalu dinamis & inkonsisten.
"""

import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"

os.makedirs(MODELS_DIR, exist_ok=True)

EXCLUDED_SERVICES = {
    "cleaning": "Dikeluarkan dari pemodelan ML sesuai arahan advisor karena faktor lapangan terlalu dinamis dan inkonsisten."
}

SERVICE_CONFIGS = {
    "antar_barang_motor": {
        "name": "Antar Barang (Motor)",
        "service_key": "antar_barang_motor",
        "raw_path": str(DATA_DIR / "antar_barang_motor" / "dataset_antarbarang_motor.csv"),
        "train_path": str(DATA_DIR / "antar_barang_motor" / "train_antarbarang_motor.csv"),
        "test_path": str(DATA_DIR / "antar_barang_motor" / "test_antarbarang_motor.csv"),
        "balanced_path": str(DATA_DIR / "antar_barang_motor" / "train_balanced_antarbarang_motor.csv"),
        "model_path": str(MODELS_DIR / "layer2_antar_barang_motor.joblib"),
        "target": "total_price",
        "layer1_features": ["distance_km", "additional_stops"],
        "layer2_numeric_features": [],
        "layer2_categorical_features": [
            "is_night_order",
            "urgency_level",
            "item_condition",
            "pickup_location",
            "delivery_location",
        ],
        "layer2_min_cap": 0,
        "layer2_max_cap": 40000,
        "layer2_alpha": 1.0,
        "min_total_price": 15000,
        "round_unit": 500,
        "business_notes": (
            "Layer 1 SOP: 0-3 km = Rp15.000 (+Rp2.000/km OSRM) + Rp5.000/stop. "
            "Layer 2 ML (Aditif Terbatas [Rp0, Rp40.000]): memprediksi tambahan dinamis "
            "berdasarkan jam malam, urgensi, kondisi barang, dan konteks rute."
        ),
    },
    "antar_barang_mobil": {
        "name": "Antar Barang (Mobil / Pickup)",
        "service_key": "antar_barang_mobil",
        "raw_path": str(DATA_DIR / "antar_barang_mobil" / "dataset_antarbarang_mobil.csv"),
        "train_path": str(DATA_DIR / "antar_barang_mobil" / "train_antarbarang_mobil.csv"),
        "test_path": str(DATA_DIR / "antar_barang_mobil" / "test_antarbarang_mobil.csv"),
        "balanced_path": str(DATA_DIR / "antar_barang_mobil" / "train_balanced_antarbarang_mobil.csv"),
        "model_path": str(MODELS_DIR / "layer2_antar_barang_mobil.joblib"),
        "target": "total_price",
        "layer1_features": ["distance_km", "additional_stops"],
        "layer2_numeric_features": [],
        "layer2_categorical_features": [
            "is_night_order",
            "urgency_level",
            "item_condition",
            "pickup_location",
            "delivery_location",
        ],
        "layer2_min_cap": 0,
        "layer2_max_cap": 98000,
        "layer2_alpha": 1.0,
        "min_total_price": 175000,
        "round_unit": 1000,
        "business_notes": (
            "Layer 1 SOP: 0-3 km = Rp175.000 (+Rp10.000/km OSRM) + Rp25.000/stop. "
            "Layer 2 ML (Aditif Terbatas [Rp0, Rp98.000]): memprediksi tambahan helper/heavy "
            "dan penalti malam/urgent secara terkendali."
        ),
    },
    "titip_beli": {
        "name": "Titip Beli",
        "service_key": "titip_beli",
        "raw_path": str(DATA_DIR / "titip_beli" / "dataset_dss_titip_beli.csv"),
        "train_path": str(DATA_DIR / "titip_beli" / "train_titip_beli.csv"),
        "test_path": str(DATA_DIR / "titip_beli" / "test_titip_beli.csv"),
        "balanced_path": str(DATA_DIR / "titip_beli" / "train_balanced_titip_beli.csv"),
        "model_path": str(MODELS_DIR / "layer2_titip_beli.joblib"),
        "target": "total_price",
        "layer1_features": ["distance_km"],
        "layer2_numeric_features": ["item_count", "store_count"],
        "layer2_categorical_features": [
            "shopping_location",
            "difficulty_item",
            "difficulty_level",
        ],
        "layer2_min_cap": 5000,
        "layer2_max_cap": 15000,
        "layer2_alpha": 1.0,
        "min_total_price": 20000,
        "round_unit": 500,
        "business_notes": (
            "Layer 1 SOP: Ongkir 0-3 km = Rp15.000 (+Rp2.000/km OSRM). "
            "Layer 2 ML (Aditif Terbatas [Rp5.000, Rp15.000]): memprediksi fee jasa & "
            "kompleksitas belanja berdasarkan lokasi, jumlah item, jumlah toko, dan kesulitan."
        ),
    },
}

METADATA_PATH = str(MODELS_DIR / "model_metadata_2layer.json")


def get_service_config(service_key: str) -> dict:
    if service_key in EXCLUDED_SERVICES:
        raise ValueError(
            f"Layanan '{service_key}' tidak menggunakan model ML pada arsitektur 2-Layer: "
            f"{EXCLUDED_SERVICES[service_key]}"
        )
    if service_key not in SERVICE_CONFIGS:
        raise KeyError(
            f"Layanan '{service_key}' tidak ditemukan. Pilihan: {list(SERVICE_CONFIGS.keys())}"
        )
    return SERVICE_CONFIGS[service_key]
