"""
Script wrapper untuk menjalankan pelatihan seluruh pipeline dari modul src.
Dipertahankan agar kompatibel dengan eksekusi `python scripts/train_pipeline.py`.
"""

from src.train import train_all
from src.predict import PricePredictor

if __name__ == "__main__":
    train_all()

    print("\n" + "="*60)
    print("PENGUJIAN INFERENSI 4 MODEL TERSIMPAN (SIMULASI API REQUEST)")
    print("="*60)

    test_payloads = {
        "antar_barang_motor": {
            "distance_km": 5.4,
            "pickup_location": "Samarinda Ulu",
            "delivery_location": "Sungai Kunjang",
            "additional_stops": 1,
            "urgency_level": "urgent",
            "item_condition": "standard",
            "is_night_order": 0
        },
        "antar_barang_mobil": {
            "distance_km": 8.0,
            "pickup_location": "Samarinda Kota",
            "delivery_location": "Palaran",
            "additional_stops": 1,
            "urgency_level": "normal",
            "item_condition": "heavy",
            "is_night_order": 1
        },
        "titip_beli": {
            "item_count": 4,
            "difficulty_item": "sedang/banyak",
            "shopping_location": "Mall Lembuswana",
            "store_count": 2,
            "difficulty_level": "sederhana",
            "distance_km": 5.0
        },
        "cleaning": {
            "distance_km": 6.5,
            "customer_location": "Samarinda Ulu",
            "dirt_level": "general cleaning",
            "worker_count": 2,
            "duration_hours": 2.5
        }
    }

    for s_key, payload in test_payloads.items():
        res = PricePredictor.predict(s_key, payload)
        print(f"\n[{res['service']}]")
        print("  Input Payload :", payload)
        print(f"  Prediksi Raw  : Rp {res['raw_price']:,.2f}")
        print(f"  Rekomendasi   : Rp {res['recommended_price']:,.0f}")
