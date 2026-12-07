# 📂 Direktori Data - Smart Pricing Predictor

Direktori ini digunakan untuk menyimpan dataset yang digunakan dalam pelatihan model prediksi harga layanan UMKM *disuruhsuruh*.

---

## 📌 Status Dataset Saat Ini
* **Sample / Mock Data (`data/sample/`):**
  Telah disediakan dataset tiruan berbasis aturan bisnis PRD UMKM di Samarinda (radius operasional 25 km) agar alur machine learning dapat langsung diuji secara menyeluruh.
* **Dataset Riil (Tim Data Science):**
  Sedang dirangkai oleh tim Data Science. Ketika dataset sudah siap, letakkan file CSV langsung di dalam folder `data/` ini.

---

## 🎯 Panduan File Target dari Tim Data Science

Ketika tim Data Science telah menyelesaikan penyusunan dataset, silakan letakkan file dengan penamaan berikut:

### 1. `antar_barang_dataset.csv`
* **Fitur Input ($X$):**
  - `distance_km` (float): Jarak tempuh riil dalam km (Samarinda max ~25 km).
  - `pickup_location` (kategori): Kecamatan/lokasi penjemputan.
  - `delivery_location` (kategori): Kecamatan/lokasi pengantaran.
  - `additional_stops` (integer): Jumlah titik singgah tambahan (0, 1, 2, ...).
  - `urgency_level` (kategori): Tingkat urgensi (`standar`, `cepat`, `kilat`).
  - `item_condition` (kategori): Kondisi barang (`normal`, `fragile`, `heavy`).
  - `is_night_order` (integer/boolean): Order malam hari di atas jam 21.00 (0 atau 1).
* **Target ($y$):** `total_price` (integer)
* ⚠️ **Catatan Khusus (Awas Data Leakage):** Pastikan `distance_km` bukan hasil turunan dari rumus harga, melainkan jarak riil rute.

---

### 2. `titip_beli_dataset.csv`
* **Fitur Input ($X$):**
  - `item_count` (integer): Jumlah barang titipan.
  - `difficulty_item` (kategori): Tingkat kesulitan barang (`mudah`, `sedang`, `sulit`).
  - `shopping_location` (kategori): Lokasi toko/pasar di Samarinda (misal Pasar Segiri, Mall Lembuswana).
  - `store_count` (integer): Jumlah toko yang dikunjungi.
  - `difficulty_level` (kategori): Tingkat kesulitan pesanan (`ringan`, `sedang`, `berat`).
  - `distance_km` (float): Jarak rute titip beli ke pelanggan.
* **Target ($y$):** `total_price` (integer)

---

### 3. `cleaning_dataset.csv`
* **Fitur Input ($X$):**
  - `cleaning_type` (kategori): Tipe jasa (`sapu_pel_standar`, `deep_cleaning`, `bersih_kamar_mandi`, `pindahan_kos_rumah`).
  - `area_size_m2` (float): Luas area yang dibersihkan (boleh kosong / NaN, pipeline kami siap mengimputasi).
  - `dirt_level` (kategori): Tingkat kekotoran (`ringan`, `sedang`, `berat`).
  - `room_count` (float/integer): Jumlah ruangan (boleh kosong / NaN, pipeline siap mengimputasi).
  - `duration_hours` (float): Estimasi jam pengerjaan (minimal 2 jam).
  - `special_equipment` (kategori): Perlu alat khusus (`ya` / `tidak`).
  - `customer_location` (kategori): Kecamatan domisili pelanggan di Samarinda.
* **Target ($y$):** `total_price` (integer)

---

## 🔄 Bagaimana Cara Mengintegrasikan Dataset Baru?
1. Letakkan file CSV di folder `data/` ini.
2. Buka file notebook `smart_pricing_predictor.ipynb`.
3. Jika nama kolom berbeda dari spesifikasi di atas, sesuaikan nama kolom di kamus `SERVICE_CONFIGS` pada Bagian 1 notebook.
4. Klik **Run All** di notebook. Model pipeline otomatis di-fit ulang dan disimpan ke folder `models/`.

