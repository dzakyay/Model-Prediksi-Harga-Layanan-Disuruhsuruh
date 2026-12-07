"""
Engine Deterministik Layer 1 (Harga Awal SOP - Tanpa Machine Learning).
Menghitung tarif dasar statis menggunakan aturan baku SOP BAB 1 & BAB 2 UMKM disuruhsuruh.
"""

import math
import numpy as np
import pandas as pd


def _safe_float(val, default: float = 0.0) -> float:
    if val is None or pd.isna(val):
        return default
    return float(val)


def _safe_int(val, default: int = 0) -> int:
    if val is None or pd.isna(val):
        return default
    return int(float(val))


def compute_layer1_breakdown(service_key: str, row: dict | pd.Series) -> dict:
    """
    Menghitung rincian komponen Harga Awal (Layer 1) untuk satu pesanan
    murni berdasarkan rumus SOP tanpa ML.
    """
    dist = max(0.0, _safe_float(row.get("distance_km"), 0.0))

    if service_key == "antar_barang_motor":
        stops = max(0, _safe_int(row.get("additional_stops"), 0))
        base_tariff = 15000
        distance_fee = int(math.ceil(max(0.0, dist - 3.0)) * 2000)
        stops_fee = stops * 5000
        return {
            "base_tariff": base_tariff,
            "distance_fee": distance_fee,
            "additional_stops_fee": stops_fee,
            "layer1_base_price": base_tariff + distance_fee + stops_fee,
        }

    if service_key == "antar_barang_mobil":
        stops = max(0, _safe_int(row.get("additional_stops"), 0))
        base_tariff = 175000
        distance_fee = int(math.ceil(max(0.0, dist - 3.0)) * 10000)
        stops_fee = stops * 25000
        return {
            "base_tariff": base_tariff,
            "distance_fee": distance_fee,
            "additional_stops_fee": stops_fee,
            "layer1_base_price": base_tariff + distance_fee + stops_fee,
        }

    if service_key == "titip_beli":
        base_tariff = 15000
        distance_fee = int(math.ceil(max(0.0, dist - 3.0)) * 2000)
        return {
            "base_shipping_tariff": base_tariff,
            "distance_fee": distance_fee,
            "layer1_base_price": base_tariff + distance_fee,
        }

    raise KeyError(f"Layanan '{service_key}' tidak didukung oleh Layer 1 SOP.")


def compute_layer1_series(service_key: str, df: pd.DataFrame) -> np.ndarray:
    """Menghitung array layer1_base_price secara vektorial untuk seluruh DataFrame."""
    dist = pd.to_numeric(df["distance_km"], errors="coerce").fillna(0.0).clip(lower=0.0).to_numpy()
    extra_km = np.ceil(np.maximum(0.0, dist - 3.0))

    if service_key == "antar_barang_motor":
        stops = (
            pd.to_numeric(df.get("additional_stops", 0), errors="coerce")
            .fillna(0)
            .clip(lower=0)
            .to_numpy()
        )
        return (15000 + extra_km * 2000 + stops * 5000).astype(float)

    if service_key == "antar_barang_mobil":
        stops = (
            pd.to_numeric(df.get("additional_stops", 0), errors="coerce")
            .fillna(0)
            .clip(lower=0)
            .to_numpy()
        )
        return (175000 + extra_km * 10000 + stops * 25000).astype(float)

    if service_key == "titip_beli":
        return (15000 + extra_km * 2000).astype(float)

    raise KeyError(f"Layanan '{service_key}' tidak didukung oleh Layer 1 SOP.")
