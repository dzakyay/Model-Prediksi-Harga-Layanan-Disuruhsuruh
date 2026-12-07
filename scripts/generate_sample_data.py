"""
Script untuk membuat mock/sample dataset sesuai PRD UMKM disuruhsuruh (Samarinda).
Dibuat sebagai baseline sementara selagi Tim Data Science menyiapkan dataset riil.
"""

import numpy as np
import pandas as pd
import os

np.random.seed(42)

os.makedirs("data/sample", exist_ok=True)

# 1. SAMPLE ANTAR BARANG
n_samples = 600

kecamatan_samarinda = [
    "Samarinda Ulu", "Samarinda Ilir", "Samarinda Kota", "Sungai Kunjang",
    "Sungai Pinang", "Samarinda Seberang", "Palaran", "Sambutan", 
    "Loa Janan Ilir", "Samarinda Utara"
]

distances = np.round(np.random.uniform(0.5, 22.0, n_samples), 1)
pickup_locs = np.random.choice(kecamatan_samarinda, n_samples)
delivery_locs = np.random.choice(kecamatan_samarinda, n_samples)
additional_stops = np.random.choice([0, 1, 2, 3], n_samples, p=[0.70, 0.18, 0.08, 0.04])
urgency_levels = np.random.choice(["standar", "cepat", "kilat"], n_samples, p=[0.60, 0.25, 0.15])
item_conditions = np.random.choice(["normal", "fragile", "heavy"], n_samples, p=[0.70, 0.18, 0.12])
is_night_orders = np.random.choice([0, 1], n_samples, p=[0.80, 0.20])

# Hitung total_price berdasarkan aturan bisnis PRD + variasi wajar
# Dasar 0-3 km = 15.000, tambahan km = 2.000/km
dist_fee = np.where(distances <= 3.0, 15000, 15000 + (distances - 3.0) * 2000)
stops_fee = additional_stops * 5000

urgency_fee_map = {"standar": 0, "cepat": 5000, "kilat": 10000}
urgency_fees = np.array([urgency_fee_map[u] for u in urgency_levels])

item_fee_map = {"normal": 0, "fragile": 3000, "heavy": 5000}
item_fees = np.array([item_fee_map[c] for c in item_conditions])

night_fees = is_night_orders * 5000

# Noise acak (antara -1500 sampai +1500, dibulatkan ke kelipatan 500)
noise = np.random.randint(-3, 4, n_samples) * 500

total_price_antar = dist_fee + stops_fee + urgency_fees + item_fees + night_fees + noise
# Pastikan tidak ada harga di bawah batas wajar (minimal Rp 15.000)
total_price_antar = np.maximum(15000, np.round(total_price_antar / 500) * 500).astype(int)

df_antar = pd.DataFrame({
    "distance_km": distances,
    "pickup_location": pickup_locs,
    "delivery_location": delivery_locs,
    "additional_stops": additional_stops,
    "urgency_level": urgency_levels,
    "item_condition": item_conditions,
    "is_night_order": is_night_orders,
    "total_price": total_price_antar
})
df_antar.to_csv("data/sample/sample_antar_barang.csv", index=False)
print("Berhasil membuat data/sample/sample_antar_barang.csv:", len(df_antar), "baris")


# 2. SAMPLE TITIP BELI
shopping_spots = [
    "Pasar Segiri", "Mall Lembuswana", "Big Mall Samarinda", "Pasar Pagi", 
    "Samarinda Central Plaza", "Toko Swalayan Lokal", "Pasar Kedondong"
]

item_counts = np.random.randint(1, 16, n_samples)
difficulty_items = np.random.choice(["mudah", "sedang", "sulit"], n_samples, p=[0.55, 0.30, 0.15])
shopping_locations = np.random.choice(shopping_spots, n_samples)
store_counts = np.random.choice([1, 2, 3, 4], n_samples, p=[0.65, 0.22, 0.09, 0.04])
difficulty_levels = np.random.choice(["ringan", "sedang", "berat"], n_samples, p=[0.60, 0.25, 0.15])
dist_titip = np.round(np.random.uniform(1.0, 18.0, n_samples), 1)

# Aturan PRD: Fee jasa: sederhana (+Rp5.000), banyak item (+Rp10.000), rumit/banyak toko (>= Rp15.000) + ongkir jarak
service_fees = np.where(item_counts <= 3, 5000, np.where(item_counts <= 7, 10000, 15000))
diff_fees = np.where(difficulty_levels == "sedang", 3000, np.where(difficulty_levels == "berat", 7000, 0))
store_fees = (store_counts - 1) * 5000
dist_titip_fee = np.where(dist_titip <= 3.0, 10000, 10000 + (dist_titip - 3.0) * 2000)

noise_titip = np.random.randint(-2, 3, n_samples) * 500
total_price_titip = service_fees + diff_fees + store_fees + dist_titip_fee + noise_titip
total_price_titip = np.maximum(15000, np.round(total_price_titip / 500) * 500).astype(int)

df_titip = pd.DataFrame({
    "item_count": item_counts,
    "difficulty_item": difficulty_items,
    "shopping_location": shopping_locations,
    "store_count": store_counts,
    "difficulty_level": difficulty_levels,
    "distance_km": dist_titip,
    "total_price": total_price_titip
})
df_titip.to_csv("data/sample/sample_titip_beli.csv", index=False)
print("Berhasil membuat data/sample/sample_titip_beli.csv:", len(df_titip), "baris")


# 3. SAMPLE CLEANING
cleaning_types = [
    "sapu_pel_standar", "deep_cleaning", "bersih_kamar_mandi", "pindahan_kos_rumah"
]
dirt_levels = ["ringan", "sedang", "berat"]

cl_types = np.random.choice(cleaning_types, n_samples, p=[0.45, 0.25, 0.18, 0.12])
area_sizes = np.round(np.random.uniform(18.0, 150.0, n_samples), 1)
d_levels = np.random.choice(dirt_levels, n_samples, p=[0.50, 0.35, 0.15])
room_counts = np.random.randint(1, 7, n_samples)
duration_hrs = np.round(np.random.uniform(2.0, 6.5, n_samples), 1)  # Minimal 2 jam
special_eq = np.random.choice(["tidak", "ya"], n_samples, p=[0.75, 0.25])
cust_locs = np.random.choice(kecamatan_samarinda, n_samples)

# Biaya dasar: 35.000 / jam (min 2 jam = 70.000)
hourly_fee = duration_hrs * 35000
type_fee_map = {
    "sapu_pel_standar": 0, 
    "bersih_kamar_mandi": 20000, 
    "deep_cleaning": 30000, 
    "pindahan_kos_rumah": 45000
}
type_fees = np.array([type_fee_map[t] for t in cl_types])
dirt_fees = np.where(d_levels == "sedang", 15000, np.where(d_levels == "berat", 30000, 0))
eq_fees = np.where(special_eq == "ya", 25000, 0)
transport_fees = np.random.choice([10000, 15000, 20000], n_samples)

noise_clean = np.random.randint(-3, 4, n_samples) * 500
total_price_clean = hourly_fee + type_fees + dirt_fees + eq_fees + transport_fees + noise_clean
total_price_clean = np.maximum(70000, np.round(total_price_clean / 1000) * 1000).astype(int)

# Injeksi missing values di area_size_m2 dan room_count (sekitar 12-15% kosong)
mask_area_missing = np.random.rand(n_samples) < 0.12
mask_room_missing = np.random.rand(n_samples) < 0.15

area_sizes_with_nan = area_sizes.copy()
area_sizes_with_nan[mask_area_missing] = np.nan

room_counts_with_nan = room_counts.astype(float).copy()
room_counts_with_nan[mask_room_missing] = np.nan

df_clean = pd.DataFrame({
    "cleaning_type": cl_types,
    "area_size_m2": area_sizes_with_nan,
    "dirt_level": d_levels,
    "room_count": room_counts_with_nan,
    "duration_hours": duration_hrs,
    "special_equipment": special_eq,
    "customer_location": cust_locs,
    "total_price": total_price_clean
})
df_clean.to_csv("data/sample/sample_cleaning.csv", index=False)
print("Berhasil membuat data/sample/sample_cleaning.csv:", len(df_clean), "baris")
print("Null count cleaning - area_size_m2:", df_clean["area_size_m2"].isna().sum(), 
      "| room_count:", df_clean["room_count"].isna().sum())

