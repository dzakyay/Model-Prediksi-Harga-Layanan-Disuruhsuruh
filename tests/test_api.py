"""
Automated test suite untuk REST API FastAPI Smart Pricing Predictor V2 (2-Layer).
"""

from fastapi.testclient import TestClient
from app import app

client = TestClient(app)


def test_health_and_docs():
    res_root = client.get("/")
    assert res_root.status_code == 200
    assert res_root.json()["docs_url"] == "/docs"

    res_health = client.get("/api/v1/health")
    assert res_health.status_code == 200
    data = res_health.json()
    assert data["status"] == "healthy"
    assert set(data["models"].keys()) == {
        "antar_barang_motor",
        "antar_barang_mobil",
        "titip_beli",
    }
    assert all(v == "ready" for v in data["models"].values())
    assert "cleaning" in data["excluded_services"]

    res_docs = client.get("/docs")
    assert res_docs.status_code == 200

    res_openapi = client.get("/openapi.json")
    assert res_openapi.status_code == 200
    assert "/api/v1/predict/antar_barang_motor" in res_openapi.json()["paths"]


def test_services_metadata():
    res = client.get("/api/v1/services")
    assert res.status_code == 200
    body = res.json()
    assert "antar_barang_motor" in body["active_services"]
    assert "antar_barang_mobil" in body["active_services"]
    assert "titip_beli" in body["active_services"]
    assert "cleaning" in body["excluded_services"]


def test_predict_motor_normal_and_urgent():
    res_norm = client.post(
        "/api/v1/predict/antar_barang_motor",
        json={
            "pickup_location": "samarinda ulu",
            "delivery_location": "sungai kunjang",
            "distance_km": 5.4,
            "additional_stops": 0,
            "urgency_level": "normal",
            "item_condition": "standar",
            "is_night_order": 0,
        },
    )
    assert res_norm.status_code == 200
    b_norm = res_norm.json()
    assert b_norm["layer1_base_price"] == 21000
    assert b_norm["layer2_delta_rp"] == 0
    assert b_norm["recommended_price"] == 21000

    res_urg = client.post(
        "/api/v1/predict/antar_barang_motor",
        json={
            "pickup_location": "Samarinda Ulu",
            "delivery_location": "Samarinda Ilir",
            "distance_km": 6.8,
            "additional_stops": 1,
            "urgency_level": "urgent",
            "item_condition": "heavy",
            "is_night_order": 1,
        },
    )
    assert res_urg.status_code == 200
    b_urg = res_urg.json()
    assert b_urg["layer1_base_price"] == 28000
    assert 0 <= b_urg["layer2_delta_rp"] <= 40000
    assert b_urg["recommended_price"] == b_urg["layer1_base_price"] + b_urg["layer2_delta_rp"]


def test_predict_mobil_and_alpha_scaling():
    res = client.post(
        "/api/v1/predict/antar_barang_mobil",
        json={
            "pickup_location": "Samarinda Kota",
            "delivery_location": "Samarinda Utara",
            "distance_km": 3.0,
            "additional_stops": 0,
            "urgency_level": "urgent",
            "item_condition": "heavy",
            "is_night_order": 0,
            "alpha": 0.5,
        },
    )
    assert res.status_code == 200
    body = res.json()
    assert body["layer1_base_price"] == 175000
    assert body["layer2_alpha"] == 0.5
    assert body["layer2_delta_rp"] == 49000
    assert body["recommended_price"] == 224000


def test_predict_titip_beli_and_dynamic_route():
    payload = {
        "shopping_location": "Pasar Segiri",
        "item_count": 9,
        "store_count": 2,
        "difficulty_item": "sulit/khusus",
        "difficulty_level": "kompleks",
        "distance_km": 5.2,
    }
    res_direct = client.post("/api/v1/predict/titip_beli", json=payload)
    assert res_direct.status_code == 200
    body = res_direct.json()
    assert body["layer1_base_price"] == 21000
    assert body["layer2_delta_rp"] == 15000
    assert body["recommended_price"] == 36000

    # shopping_location opsional: boleh tidak dikirim, null, atau string kosong ""
    for empty_loc in [{}, {"shopping_location": None}, {"shopping_location": "   "}]:
        p_opt = {
            "item_count": 3,
            "store_count": 1,
            "difficulty_item": "sederhana",
            "difficulty_level": "sederhana",
            "distance_km": 4.0,
            **empty_loc,
        }
        res_opt = client.post("/api/v1/predict/titip_beli", json=p_opt)
        assert res_opt.status_code == 200
        b_opt = res_opt.json()
        assert b_opt["layer1_base_price"] == 17000
        assert b_opt["layer2_delta_rp"] == 5000
        assert b_opt["recommended_price"] == 22000


def test_error_handling_validation_excluded_and_not_found():
    # 1. Invalid negative distance -> 422
    res_bad = client.post(
        "/api/v1/predict/antar_barang_motor",
        json={
            "pickup_location": "Samarinda Ulu",
            "delivery_location": "Samarinda Ilir",
            "distance_km": -2.5,
        },
    )
    assert res_bad.status_code == 422
    err_bad = res_bad.json()
    assert err_bad["status"] == "error"
    assert err_bad["error_code"] == "INVALID_INPUT"
    assert len(err_bad["details"]) >= 1

    # 2. Invalid dynamic payload -> 422
    res_bad_dyn = client.post(
        "/api/v1/predict/titip_beli",
        json={"shopping_location": "Apotek", "item_count": 0, "distance_km": 2.0},
    )
    assert res_bad_dyn.status_code == 422
    assert res_bad_dyn.json()["error_code"] == "INVALID_INPUT"

    # 3. Excluded service 'cleaning' -> 400
    res_clean = client.post("/api/v1/predict/cleaning", json={"distance_km": 5.0})
    assert res_clean.status_code == 400
    assert res_clean.json()["error_code"] == "SERVICE_EXCLUDED_OR_INVALID"

    # 4. Unknown service -> 404
    res_unk = client.post("/api/v1/predict/layanan_palsu", json={"distance_km": 5.0})
    assert res_unk.status_code == 404
    assert res_unk.json()["error_code"] == "SERVICE_NOT_FOUND"
