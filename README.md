# Smart Pricing Predictor V2 (Arsitektur 2-Layer) — UMKM *disuruhsuruh* (Samarinda)

**Capstone Project - AI Engineer (AE)**  
**Tim:** A26-CS031 (PIC AI: Dzaky)  
**Lokasi Operasional:** Kota Samarinda, Kalimantan Timur  

---

## 1. Latar Belakang Masalah & Pengguna Sasaran

### Permasalahan yang Diselesaikan
UMKM *disuruhsuruh* melayani jasa kurir lokal di Kota Samarinda (Antar Barang Motor, Antar Barang Mobil/Pickup, dan Titip Beli). Sistem ini mengotomasi estimasi tarif secara transparan dan konsisten menggunakan arsitektur **2-Layer**: tarif dasar baku dihitung oleh aturan SOP (**Layer 1**), sedangkan faktor penambah dinamis diprediksi oleh model Machine Learning (**Layer 2**).

### Pengguna Sasaran
1. **Admin & Pemilik UMKM *disuruhsuruh*:** Memperoleh kalkulasi tarif otomatis yang konsisten dengan SOP internal.
2. **Mitra Kurir / Driver:** Melihat rincian tarif dasar dan tambahan kondisi order secara transparan.
3. **Pelanggan (Customer):** Mendapatkan estimasi harga langsung di form pemesanan tanpa menunggu perhitungan manual admin.

### Penanganan Masalah Sebelum Ada Solusi
- Admin menentukan tarif secara manual memakai **Google Maps dan kalkulator**, yang memakan waktu **5–10 menit per transaksi**.
- Pelanggan harus menghubungi admin lewat **WhatsApp** hanya untuk menanyakan perkiraan tarif.
- Penentuan biaya tambahan (barang berat, order malam, urgensi, atau titip beli banyak item) rawan tidak seragam antar petugas.

---

## 2. Arsitektur 2-Layer & Alur Data 4 Tahap

$$\text{Total\_Harga} = \text{Harga\_Awal}_{\text{Layer 1}} + \text{clip}\big(\alpha \times \widehat{\Delta}_{\text{Layer 2}},\ \text{min\_cap},\ \text{max\_cap}\big)$$

- **Layer 1 (Harga Awal SOP):** Perhitungan deterministik (`if-else`) sesuai SOP BAB 1 & BAB 2.
- **Layer 2 (Faktor Penambah ML):** Model Random Forest yang memprediksi `layer2_delta_rp` dengan batas nominal SOP dan parameter bobot `alpha` (default `1.0`).
- **Cakupan Layanan:** `antar_barang_motor`, `antar_barang_mobil`, dan `titip_beli` (`cleaning` dikecualikan dari pemodelan ML karena variabel lapangannya terlalu dinamis dan inkonsisten).

| Tahap | Antar Barang (Motor & Mobil) | Titip Beli |
| :--- | :--- | :--- |
| **1. Input User (Frontend)** | `pickup_location`, `delivery_location`, `additional_stops`, `urgency_level`, `item_condition` | `item_count`, `store_count`, `difficulty_item`, `difficulty_level`, `shopping_location` *(opsional)* |
| **2. Otomatis Sistem (Backend)** | `distance_km` (OSRM/Maps API), `is_night_order` (`1` jika 22.00–06.00 WIB) | `distance_km` (OSRM/Maps API) |
| **3. Layer 1 (SOP If-Else)** | **Motor:** Rp 15.000 (0–3 km) + Rp 2.000/km + Rp 5.000/stop<br>**Mobil:** Rp 175.000 (0–3 km) + Rp 10.000/km + Rp 25.000/stop | Rp 15.000 (0–3 km) + Rp 2.000/km |
| **4. Layer 2 (Model ML)** | `is_night_order`, `urgency_level`, `item_condition`, `pickup_location`, `delivery_location` | `shopping_location` *(opsional)*, `item_count`, `store_count`, `difficulty_item`, `difficulty_level` |

---

## 3. Sumber Data, API Publik & Library

1. **Dataset Tim Data Science & Internal UMKM (`data/`):**
   - `data/antar_barang_motor/` (`dataset_antarbarang_motor.csv`, `train_*`, `test_*`, `train_balanced_*`) — 2.000 baris (1.600 train / 400 test).
   - `data/antar_barang_mobil/` (`dataset_antarbarang_mobil.csv`, `train_*`, `test_*`, `train_balanced_*`) — 2.000 baris (1.600 train / 400 test).
   - `data/titip_beli/` (`dataset_dss_titip_beli.csv`, `train_*`, `test_*`, `train_balanced_*`) — 2.000 baris (1.600 train / 400 test).
   - `data/disuruhsuruh/Pencatatan_orderan_disuruhsuruh.xlsx` — 516 catatan transaksi riil UMKM sebagai kalibrasi SOP internal BAB 0–5.
2. **Dataset Publik Referensi Distribusi Fitur:**
   - **Olist Brazilian E-Commerce Dataset:** Sebaran jarak pengiriman lokal (`jarak_olist_lokal`).
   - **Delivery Cost Prediction / Raw Delivery Data:** Probabilitas barang berat (`p_heavy`) dan prioritas pesanan.
   - **Indonesia E-Commerce Logistics:** Rasio layanan ekspres (`p_urgent`) dan *benchmark* tarif IDR.
   - **Dunnhumby & Omnichannel Retail Dataset:** Distribusi jumlah barang (`item_count`) dan tingkat kesulitan fisik barang (`difficulty_item`) pada Titip Beli.
3. **API & Topologi Geografis Publik:**
   - **OSRM (Open Source Routing Machine):** Jarak rute berkendara aktual antarkecamatan & lokasi belanja di Kota Samarinda.
   - **OpenStreetMap Nominatim:** Geocoding koordinat 10 kecamatan Samarinda dan 9 lokasi belanja populer.
4. **Library Python (`requirements.txt`):**
   - `numpy`, `pandas`, `scikit-learn`, `joblib`, `matplotlib`, `openpyxl`, `fastapi`, `uvicorn`, `pydantic`, `a2wsgi`, `pytest`, `httpx`.

---

## 4. Perbandingan Model & Pemilihan Model Terbaik

Seluruh model dilatih dari nol pada `train_*.csv` (1.600 baris) dan dievaluasi pada **Official Test Set (`test_*.csv`, 400 sampel)** menggunakan metrik **MAE**, **RMSE**, dan **$R^2$** (target PRD: $\text{MAE} \le \text{Rp } 5.000$).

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

### Alasan Pemilihan Model Terbaik (`Tuned Random Forest Regressor`)
1. **Menangkap Interaksi Non-Linear:** Pada **Mobil** (aturan *urgent OR night* tidak ditumpuk) dan **Titip Beli** (ambang `item_count >= 5` serta kombinasi `store_count > 1` / `difficulty_level`), `Linear Regression` menghasilkan MAE Rp 1.393,42 dan Rp 1.198,38, sedangkan `Random Forest` mencapai **MAE Rp 0,00 ($R^2 = 1.0000$)**.
2. **Stabilitas Ensemble:** Dibanding `Decision Tree` tunggal, `Random Forest` lebih stabil terhadap variasi data baru (terbukti pada Motor: MAE RF Rp 796,06 lebih baik daripada Decision Tree Rp 825,35).
3. **Keseragaman Pipeline:** Meskipun `Linear Regression` unggul tipis Rp 1,22 pada Motor (Rp 765,48 vs Rp 766,70), `Tuned Random Forest` dipilih demi keseragaman arsitektur ensemble di seluruh layanan.

---

## 5. Eksperimen Keseimbangan Data & Hyperparameter Tuning

### Pemeriksaan Keseimbangan Data (`Train Asli` vs `Train Balanced`)
Pengujian dilakukan pada **Official Test Set (400 sampel)** tanpa *data leakage*:

| Layanan | Ukuran Train Asli | Ukuran Balanced | Total MAE Asli (Rp) | Total MAE Balanced (Rp) | Efek Balancing |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Antar Barang (Motor)** | 1.600 | 2.772 | **Rp 796,06** | Rp 819,72 | Tidak Meningkat (Train Asli Optimal) |
| **Antar Barang (Mobil)** | 1.600 | 2.625 | **Rp 0,00** | Rp 0,00 | Tidak Meningkat (Train Asli Optimal) |
| **Titip Beli** | 1.600 | 1.695 | **Rp 0,00** | Rp 0,00 | Tidak Meningkat (Train Asli Optimal) |

**Penanganan:** Dataset `train_balanced_*.csv` hasil *oversampling* kuantil harga diuji terhadap test set resmi. Karena distribusi data asli (1.600 baris) sudah mewakili seluruh kombinasi fitur Layer 2, penambahan baris duplikat tidak meningkatkan akurasi sehingga model final dilatih menggunakan **data latih asli**.

### Pengaruh Hyperparameter Tuning (`GridSearchCV` 3-Fold CV)
Parameter yang diuji: `n_estimators` (`[50, 100]`), `max_depth` (`[None, 10, 20]`), `min_samples_split` (`[2, 5]`).
- **Motor:** Parameter terbaik (`max_depth=10, min_samples_split=5, n_estimators=100`) menurunkan MAE dari **Rp 796,06 menjadi Rp 766,70** ($R^2$ naik dari `0.9515` menjadi `0.9545`).
- **Mobil & Titip Beli:** Parameter terbaik (`max_depth=None, min_samples_split=2, n_estimators=50`) mempertahankan **MAE Rp 0,00 ($R^2 = 1.0000$)** dengan jumlah pohon lebih ringan.

### Pengendalian Bobot Layer 2 (*Guardrail SOP* & Sensitivitas `alpha`)

| Layanan | Guardrail Layer 2 (Rp) | Rata-rata Porsi Layer 2 (`alpha=1.0`) | `alpha=0.8` (MAE / Porsi) | `alpha=0.6` (MAE / Porsi) |
| :--- | :---: | :---: | :---: | :---: |
| **Antar Barang (Motor)** | `[0, 40.000]` | 9,32% | Rp 912,95 / 8,02% | Rp 1.259,39 / 6,51% |
| **Antar Barang (Mobil)** | `[0, 98.000]` | 8,15% | Rp 4.347,00 / 6,83% | Rp 8.694,00 / 5,38% |
| **Titip Beli** | `[5.000, 15.000]` | 34,11% | Rp 1.692,50 / 30,43% | Rp 3.385,00 / 26,07% |

---

## 6. Struktur Direktori Proyek

```text
Model Prediksi Harga Layanan Dua Layer/
├── data/
├── models/
│   ├── layer2_antar_barang_motor.joblib
│   ├── layer2_antar_barang_mobil.joblib
│   ├── layer2_titip_beli.joblib
│   └── model_metadata_2layer.json
├── notebooks/
├── scripts/
│   └── generate_notebook_2layer.py
├── src/
│   ├── __init__.py
│   ├── api.py
│   ├── config.py
│   ├── layer1_sop.py
│   ├── models.py
│   ├── predict.py
│   ├── preprocessing.py
│   ├── schemas.py
│   └── train.py
├── tests/
│   └── test_api.py
├── app.py
├── wsgi_pa.py
├── Dockerfile
├── .dockerignore
├── .gitignore
├── requirements.txt
├── requirements-serve.txt
├── requirements-pa.txt
├── smart_pricing_predictor.ipynb
├── smart_pricing_predictor_2layer.ipynb
└── README.md
```

---

## 7. Panduan Penggunaan & REST API

### 1. Pelatihan Model Layer 2
```bash
python -m src.train --service all
```

### 2. Menjalankan Server FastAPI & Swagger UI
```bash
uvicorn app:app --host 0.0.0.0 --port 8000 --reload
```
Dokumentasi interaktif tersedia di `/docs` dan skema OpenAPI di `/openapi.json`.

| Method | Endpoint | Fungsi |
| :--- | :--- | :--- |
| `GET` | `/api/v1/health` | Status kesiapan 3 model Layer 2 |
| `GET` | `/api/v1/services` | Skema fitur & batas guardrail layanan |
| `POST` | `/api/v1/predict/antar_barang_motor` | Prediksi tarif 2-Layer Motor |
| `POST` | `/api/v1/predict/antar_barang_mobil` | Prediksi tarif 2-Layer Mobil/Pickup |
| `POST` | `/api/v1/predict/titip_beli` | Prediksi tarif 2-Layer Titip Beli |
| `POST` | `/api/v1/predict/{service_key}` | Endpoint dinamis (menolak `cleaning` dengan HTTP `400`) |

### 3. Automated Test Suite
```bash
python -m pytest -v
```
