# 🚚 Smart Pricing Predictor V2 (Arsitektur 2-Layer) — UMKM *disuruhsuruh* (Samarinda)

**Capstone Project - AI Engineer (AE)**  
**Tim:** A26-CS031 (PIC AI: Dzaky)  
**Lokasi Operasional UMKM:** Kota Samarinda, Kalimantan Timur  

---

## 1. Latar Belakang Masalah & Pengguna Sasaran

### 📌 Permasalahan yang Diselesaikan
UMKM *disuruhsuruh* menyediakan layanan kurir lokal di Kota Samarinda (Antar Barang Motor, Antar Barang Mobil/Pickup, dan Titip Beli). Model prediksi harga dibangun untuk mengotomasi estimasi tarif secara transparan, cepat, dan konsisten sesuai SOP resmi UMKM dengan memisahkan tarif dasar pasti (**Layer 1**) dan faktor penambah dinamis berbasis Machine Learning (**Layer 2**).

### 👥 Pengguna Sasaran
1. **Admin & Pemilik UMKM *disuruhsuruh*:** Mendapatkan alat bantu penentuan harga otomatis yang patuh terhadap SOP tarif internal dan menjaga konsistensi margin/bagi hasil.
2. **Mitra Kurir / Driver:** Mendapatkan rincian tarif dasar dan tambahan kondisi lapangan yang jelas saat menerima maupun memperbarui status pesanan.
3. **Pelanggan (Customer):** Memperoleh estimasi harga instan dan transparan di awal pemesanan tanpa perlu menunggu balasan manual admin.

### 🕰️ Penanganan Masalah Sebelum Ada Solusi
Sebelum sistem ini dibangun:
- Admin menghitung ongkos kirim secara manual menggunakan **Google Maps dan kalkulator**, yang memakan waktu **5–10 menit per transaksi**.
- Pelanggan harus menghubungi admin melalui **WhatsApp** terlebih dahulu hanya untuk menanyakan estimasi tarif.
- Penentuan biaya tambahan (barang berat, order malam, urgensi, atau titip beli banyak item) rawan tidak standar antar petugas karena belum adanya sistem kalkulasi terpusat.

---

## 2. Arsitektur 2-Layer & Alur Data 4 Tahap

Berdasarkan hasil konsultasi bersama advisor, arsitektur prediksi harga disusun menjadi **2 Layer Aditif Terbatas**:

$$\text{Total\_Harga} = \text{Harga\_Awal}_{\text{Layer 1}} + \text{clip}\big(\alpha \times \widehat{\Delta}_{\text{Layer 2}},\ \text{min\_cap},\ \text{max\_cap}\big)$$

- **Layer 1 — Harga Awal SOP (Deterministik `if-else`, Tanpa ML):** Menghitung tarif dasar statis secara pasti sesuai SOP BAB 1 & BAB 2.
- **Layer 2 — Faktor Penambah Dinamis (Model ML, Aditif Terbatas):** Memprediksi `layer2_delta_rp` dari faktor kondisi order/kerumitan lapangan dengan pembatasan nominal SOP (*guardrail*) dan bobot kalibrasi opsional `alpha` (default `1.0`).
- **Cakupan Layanan:**
  - **3 Layanan Aktif:** `antar_barang_motor`, `antar_barang_mobil`, dan `titip_beli`.
  - **Pengecualian `cleaning`:** Layanan `cleaning` dikeluarkan dari pemodelan ML karena variabel lapangannya terlalu dinamis dan inkonsisten.
- **Isolasi Notebook:** Notebook lama ([smart_pricing_predictor.ipynb](smart_pricing_predictor.ipynb) dan `notebooks/`) dipertahankan utuh; seluruh pipeline 2-Layer berada di [smart_pricing_predictor_2layer.ipynb](smart_pricing_predictor_2layer.ipynb) dan paket `src/`.

### 🔄 Alur Data 4 Tahap (Frontend → Backend → Layer 1 → Layer 2)

| Tahap | Antar Barang (Motor & Mobil) | Titip Beli |
| :--- | :--- | :--- |
| **1. Input User (Frontend)** | `pickup_location`, `delivery_location`, `additional_stops`, `urgency_level`, `item_condition` | `shopping_location`, `item_count`, `store_count`, `difficulty_item`, `difficulty_level` *(+ alamat antar)* |
| **2. Otomatis Sistem (Backend)** | `distance_km` (OSRM/Maps API), `is_night_order` (`1` jika pukul 22.00–06.00) | `distance_km` (OSRM/Maps API) |
| **3. Layer 1 (SOP If-Else, Tanpa ML)** | **Motor:** Rp 15.000 (0–3 km) + Rp 2.000/km + Rp 5.000/stop<br>**Mobil:** Rp 175.000 (0–3 km) + Rp 10.000/km + Rp 25.000/stop | Rp 15.000 (0–3 km) + Rp 2.000/km |
| **4. Layer 2 (Model ML)** | `is_night_order`, `urgency_level`, `item_condition`, `pickup_location`, `delivery_location` | `shopping_location`, `item_count`, `store_count`, `difficulty_item`, `difficulty_level` |

> **Penanganan Perubahan Saat Pengerjaan (*Re-predict*):** Karena `PricePredictorV2` bersifat *stateless* (rata-rata inferensi hangat **8,28 ms**), backend dapat memanggil ulang prediksi kapan saja jika terjadi perubahan kondisi di lapangan (misal barang ternyata `heavy`, jumlah toko/singgahan bertambah, atau waktu order masuk jam malam).

---

## 3. Sumber Data, API Publik & Library yang Digunakan

Seluruh model pada proyek ini dilatih mandiri dari nol (*from scratch*) menggunakan data yang disiapkan tim Data Science bersama sumber publik berikut:

1. **Dataset Internal & Tim Data Science (`data/`):**
   - `data/antar_barang_motor/` (`dataset_antarbarang_motor.csv`, `train_*`, `test_*`, `train_balanced_*`) — 2.000 baris (1.600 train / 400 test).
   - `data/antar_barang_mobil/` (`dataset_antarbarang_mobil.csv`, `train_*`, `test_*`, `train_balanced_*`) — 2.000 baris (1.600 train / 400 test).
   - `data/titip_beli/` (`dataset_dss_titip_beli.csv`, `train_*`, `test_*`, `train_balanced_*`) — 2.000 baris (1.600 train / 400 test).
   - `data/disuruhsuruh/Pencatatan_orderan_disuruhsuruh.xlsx` — 516 catatan transaksi riil UMKM sebagai kalibrasi bisnis dan SOP internal BAB 0–5.
2. **Dataset Publik Referensi Distribusi Fitur (diolah Tim DS):**
   - **Olist Brazilian E-Commerce Dataset:** Referensi sebaran jarak pengiriman lokal (`jarak_olist_lokal`).
   - **Delivery Cost Prediction / Raw Delivery Data:** Referensi probabilitas barang berat (`p_heavy`) dan prioritas pesanan.
   - **Indonesia E-Commerce Logistics:** Referensi rasio layanan ekspres (`p_urgent`) dan *benchmark* tarif IDR.
   - **Dunnhumby & Omnichannel Retail Dataset:** Referensi distribusi empiris jumlah barang (`item_count`) dan tingkat kesulitan fisik barang (`difficulty_item`) pada Titip Beli.
3. **API & Topologi Geografis Publik:**
   - **OSRM (Open Source Routing Machine):** Perhitungan jarak rute berkendara aktual antarkecamatan & lokasi belanja di Kota Samarinda.
   - **OpenStreetMap Nominatim:** Geocoding koordinat 10 kecamatan di Kota Samarinda dan 9 lokasi belanja populer.
4. **Library Python Utama (`requirements.txt`):**
   - `numpy`, `pandas`, `scikit-learn` (ColumnTransformer, LinearRegression, DecisionTreeRegressor, RandomForestRegressor, GridSearchCV), `joblib`, `matplotlib`, `openpyxl`, `fastapi`, `uvicorn`, `pydantic`, `pytest`, `httpx`.

---

## 4. Perbandingan Model & Alasan Pemilihan Model Terbaik

Seluruh kandidat model dilatih pada `train_*.csv` (1.600 baris) untuk memprediksi `layer2_delta_rp`, lalu digabungkan dengan **Layer 1 SOP** dan dievaluasi pada **Official Test Set (`test_*.csv`, 400 sampel)** menggunakan metrik yang sama (**MAE**, **RMSE**, **$R^2$**). Target Capstone PRD adalah $\text{MAE} \le \text{Rp } 5.000$.

### 📊 Tabel Perbandingan 3 Model + Tuned Random Forest

| Layanan | Konfigurasi / Model | Total MAE (Rp) | Total RMSE (Rp) | Total $R^2$ |
| :--- | :--- | :---: | :---: | :---: |
| **Antar Barang (Motor)**<br>*(Layer 1 Saja: MAE Rp 2.810,00)* | Linear Regression | **Rp 765,48** | **Rp 1.767,08** | **0.9593** |
| | Random Forest (Default) | Rp 796,06 | Rp 1.929,94 | 0.9515 |
| | Decision Tree | Rp 825,35 | Rp 2.010,49 | 0.9474 |
| | **Tuned Random Forest** *(Dipilih)* | **Rp 766,70** | **Rp 1.869,57** | **0.9545** |
| **Antar Barang (Mobil)**<br>*(Layer 1 Saja: MAE Rp 21.735,00)* | Decision Tree | Rp 0,00 | Rp 0,00 | 1.0000 |
| | Random Forest (Default) | Rp 0,00 | Rp 0,00 | 1.0000 |
| | Linear Regression | Rp 1.393,42 | Rp 3.480,68 | 0.9958 |
| | **Tuned Random Forest** *(Dipilih)* | **Rp 0,00** | **Rp 0,00** | **1.0000** |
| **Titip Beli**<br>*(Layer 1 Saja: MAE Rp 9.837,50)* | Decision Tree | Rp 0,00 | Rp 0,00 | 1.0000 |
| | Random Forest (Default) | Rp 0,00 | Rp 0,00 | 1.0000 |
| | Linear Regression | Rp 1.198,38 | Rp 1.408,33 | 0.9417 |
| | **Tuned Random Forest** *(Dipilih)* | **Rp 0,00** | **Rp 0,00** | **1.0000** |

### 🏆 Alasan Pemilihan Model Terbaik (`Tuned Random Forest Regressor`)
1. **Menangkap Interaksi Non-Linear & Aturan Ambang:** Pada **Mobil** (aturan *urgent OR night* tidak ditumpuk) dan **Titip Beli** (ambang `item_count >= 5` serta kombinasi `store_count > 1` / `difficulty_level`), `Linear Regression` gagal memodelkan interaksi non-linear sehingga menghasilkan MAE Rp 1.393,42 dan Rp 1.198,38. Sebaliknya, model berbasis pohon (`Random Forest`) mencapai **MAE Rp 0,00 ($R^2 = 1.0000$)**.
2. **Stabilitas Ensemble dibanding Single Tree:** Dibanding `Decision Tree` tunggal, `Random Forest` merata-ratakan banyak pohon sehingga lebih tahan terhadap *overfitting* dan lebih stabil ketika menerima kombinasi data baru di produksi (terbukti pada Motor: MAE RF Rp 796,06 lebih baik dari Decision Tree Rp 825,35).
3. **Konsistensi Pipeline pada Motor:** Meskipun `Linear Regression` unggul tipis Rp 1,22 pada Motor (Rp 765,48 vs Rp 766,70 pada `Tuned RF`), selisihnya sangat kecil dan `Tuned Random Forest` dipilih demi keseragaman arsitektur ensemble yang siap beradaptasi ketika data transaksi riil semakin non-linear.

---

## 5. Eksperimen Side Quest: Keseimbangan Data & Hyperparameter Tuning

### ⚖️ Pemeriksaan Keseimbangan Data (`Train Asli` vs `Train Balanced`)
Pengujian dilakukan pada **Official Test Set (400 sampel)** yang sama tanpa *data leakage*:

| Layanan | Ukuran Train Asli | Ukuran Balanced | Total MAE Asli (Rp) | Total MAE Balanced (Rp) | Efek Balancing |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Antar Barang (Motor)** | 1.600 | 2.772 | **Rp 796,06** | Rp 819,72 | Tidak Meningkat (Train Asli Optimal) |
| **Antar Barang (Mobil)** | 1.600 | 2.625 | **Rp 0,00** | Rp 0,00 | Tidak Meningkat (Train Asli Optimal) |
| **Titip Beli** | 1.600 | 1.695 | **Rp 0,00** | Rp 0,00 | Tidak Meningkat (Train Asli Optimal) |

**Penanganan & Analisis:** Tim DS menyediakan `train_balanced_*.csv` hasil *oversampling* berbasis kuantil harga. Pada arsitektur 2-Layer, karena target ML sudah disederhanakan menjadi `layer2_delta_rp`, distribusi data latih asli (1.600 baris) sudah mewakili seluruh kombinasi fitur kondisi lapangan secara lengkap. Penambahan duplikat baris dari *oversampling* tidak meningkatkan akurasi (bahkan sedikit menaikkan MAE Motor sebesar Rp 23,66), sehingga model final dilatih menggunakan **data latih asli**.

### 🎛️ Pengaruh Hyperparameter Tuning (`GridSearchCV` 3-Fold CV)
Parameter yang diuji: `n_estimators` (`[50, 100]`), `max_depth` (`[None, 10, 20]`), `min_samples_split` (`[2, 5]`).
- **Motor:** Parameter terbaik (`max_depth=10, min_samples_split=5, n_estimators=100`) **menurunkan MAE dari Rp 796,06 menjadi Rp 766,70** (turun Rp 29,36; $R^2$ naik dari `0.9515` menjadi `0.9545`) karena pembatasan kedalaman pohon meredam *noise* rentang tarif SOP.
- **Mobil & Titip Beli:** Parameter terbaik (`max_depth=None, min_samples_split=2, n_estimators=50`) mempertahankan **MAE Rp 0,00 ($R^2 = 1.0000$)** dengan jumlah pohon lebih ringkas (`50` vs `100`), sehingga ukuran artefak lebih kecil dan inferensi lebih cepat.

### 🛡️ Pengendalian Bobot Layer 2 (*Guardrail SOP* & Sensitivitas `alpha`)

| Layanan | Guardrail Layer 2 (Rp) | Rata-rata Porsi Layer 2 (`alpha=1.0`) | `alpha=0.8` (MAE / Porsi) | `alpha=0.6` (MAE / Porsi) |
| :--- | :---: | :---: | :---: | :---: |
| **Antar Barang (Motor)** | `[0, 40.000]` | 9,32% | Rp 912,95 / 8,02% | Rp 1.259,39 / 6,51% |
| **Antar Barang (Mobil)** | `[0, 98.000]` | 8,15% | Rp 4.347,00 / 6,83% | Rp 8.694,00 / 5,38% |
| **Titip Beli** | `[5.000, 15.000]` | 34,11% | Rp 1.692,50 / 30,43% | Rp 3.385,00 / 26,07% |

---

## 6. Struktur Direktori Proyek

```text
Model Prediksi Harga Layanan Dua Layer/
├── data/                                    # Dataset resmi Tim DS & pencatatan UMKM
├── models/
│   ├── layer2_antar_barang_motor.joblib     # Artefak pipeline ML Layer 2 Motor
│   ├── layer2_antar_barang_mobil.joblib     # Artefak pipeline ML Layer 2 Mobil
│   ├── layer2_titip_beli.joblib             # Artefak pipeline ML Layer 2 Titip Beli
│   └── model_metadata_2layer.json           # Ringkasan metrik & guardrail 2-Layer
├── notebooks/                               # Notebook versi 1-layer lama (tetap utuh)
├── scripts/
│   └── generate_notebook_2layer.py          # Generator notebook 2-Layer
├── src/
│   ├── __init__.py
│   ├── api.py                               # REST API FastAPI + Swagger/OpenAPI & Error Handler
│   ├── config.py                            # Konfigurasi 3 layanan & guardrail Layer 2
│   ├── layer1_sop.py                        # Engine deterministik Layer 1 (if-else SOP)
│   ├── models.py                            # Evaluasi kandidat, guardrail & GridSearchCV
│   ├── predict.py                           # PricePredictorV2 (Layer 1 + Layer 2)
│   ├── preprocessing.py                     # ColumnTransformer fitur Layer 2
│   ├── schemas.py                           # Validasi request/response Pydantic
│   └── train.py                             # CLI Training Engine 2-Layer
├── tests/
│   └── test_api.py                          # Automated tests endpoint FastAPI (pytest)
├── app.py                                   # Entrypoint Uvicorn FastAPI server
├── smart_pricing_predictor.ipynb            # Notebook 1-layer lama (tetap utuh)
├── smart_pricing_predictor_2layer.ipynb     # Notebook utama 2-Layer
├── requirements.txt
└── README.md
```

---

## 7. Panduan Penggunaan & REST API (FastAPI + Swagger)

### 1. Pelatihan Ulang Model Layer 2 (CLI)
```bash
python -m src.train --service all
```

### 2. Menjalankan Server REST API (FastAPI) & Dokumentasi Swagger
```bash
uvicorn app:app --host 0.0.0.0 --port 8000 --reload
```
Setelah server berjalan, dokumentasi API interaktif dapat langsung diakses dan dicoba melalui browser:
- **Swagger UI:** `http://localhost:8000/docs`
- **OpenAPI JSON:** `http://localhost:8000/openapi.json`

#### Daftar Endpoint & Kontrak API (Sinkron 2-Layer)
| Method | Endpoint | Fungsi |
| :--- | :--- | :--- |
| `GET` | `/api/v1/health` | Cek kesiapan 3 model Layer 2 & daftar layanan dikecualikan |
| `GET` | `/api/v1/services` | Metadata fitur Layer 1/Layer 2 & batas guardrail SOP |
| `POST` | `/api/v1/predict/antar_barang_motor` | Prediksi harga 2-Layer layanan Antar Barang Motor |
| `POST` | `/api/v1/predict/antar_barang_mobil` | Prediksi harga 2-Layer layanan Antar Barang Mobil/Pickup |
| `POST` | `/api/v1/predict/titip_beli` | Prediksi harga 2-Layer layanan Titip Beli |
| `POST` | `/api/v1/predict/{service_key}` | Endpoint dinamis (menolak `cleaning` dengan HTTP `400`) |

**Penanganan Error API Terstruktur:**
- `422 INVALID_INPUT`: Payload tidak lolos validasi Pydantic (misal `distance_km < 0` atau `item_count < 1`).
- `400 SERVICE_EXCLUDED_OR_INVALID`: Permintaan ke layanan `cleaning` yang dikecualikan dari ML.
- `404 SERVICE_NOT_FOUND`: Nama layanan tidak dikenali.
- `503 MODEL_UNAVAILABLE` / `500 INTERNAL_SERVER_ERROR`: Pesan aman untuk memicu *fallback* statis di Backend Express.js.

#### Menjalankan Automated Test Suite (`pytest`)
```bash
python -m pytest -v
```

### 3. Deployment / Hosting (Docker, Railway, Render, Hugging Face Spaces, atau VPS)
Proyek ini sudah dilengkapi `Dockerfile`, `.dockerignore`, dan `requirements-serve.txt` (khusus dependency runtime ringan tanpa dataset/notebook):

```bash
# Build image lokal
docker build -t disuruhsuruh-pricing-api .

# Jalankan container
docker run -p 8000:8000 -e ALLOWED_ORIGINS="https://domain-backend-anda.com" disuruhsuruh-pricing-api
```
- **Railway / Render / Koyeb:** Hubungkan repositori dan pilih mode **Dockerfile** (otomatis memakai `$PORT` dari platform).
- **Hugging Face Spaces:** Buat Space bertipe **Docker**, upload `Dockerfile`, `.dockerignore`, `requirements-serve.txt`, `app.py`, `src/`, serta `models/layer2_*.joblib` & `models/model_metadata_2layer.json`, lalu atur `app_port: 8000` (atau env `PORT=7860`).

### 4. Inferensi Prediksi 2-Layer via Python (`PricePredictorV2`)
```python
from src.predict import PricePredictorV2

order = {
    "pickup_location": "Samarinda Ulu",
    "delivery_location": "Samarinda Ilir",
    "additional_stops": 1,
    "urgency_level": "urgent",
    "item_condition": "heavy",
    "distance_km": 6.8,
    "is_night_order": 1,
}

result = PricePredictorV2.predict("antar_barang_motor", order)
print("Layer 1 (Harga Awal): Rp", result["layer1_base_price"])
print("Layer 2 (Penambah ML): Rp", result["layer2_delta_rp"])
print("Porsi Layer 2:", result["layer2_share_pct"], "%")
print("Total Rekomendasi: Rp", result["recommended_price"])
```

### 3. Benchmark Performa Inferensi
Pengujian lokal pada `PricePredictorV2.predict`:
- *Cold start* (termasuk load `.joblib` ke RAM): **63,39 ms**
- *Warm re-predict* (rata-rata 100× panggilan beruntun): **8,28 ms**
