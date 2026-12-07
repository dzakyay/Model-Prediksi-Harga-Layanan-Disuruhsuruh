"""
Skrip Pelatihan Terpadu Arsitektur 2-Layer (Smart Pricing Predictor V2).
Dapat dijalankan langsung melalui CLI:
    python -m src.train --service all
    python -m src.train --service antar_barang_motor
"""

import os
import json
import argparse
import joblib
import numpy as np
import pandas as pd
from datetime import datetime
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from src.config import SERVICE_CONFIGS, EXCLUDED_SERVICES, METADATA_PATH, get_service_config
from src.layer1_sop import compute_layer1_series
from src.preprocessing import build_preprocessor
from src.models import evaluate_candidate_models, tune_random_forest, apply_layer2_guardrail


def load_train_test_frames(config: dict, random_state: int = 42):
    """
    Memuat dataframe train & test resmi dari Tim DS (bebas data leakage).
    Fallback ke 80/20 split jika file terpisah belum tersedia.
    """
    train_path = config.get("train_path")
    test_path = config.get("test_path")

    if train_path and test_path and os.path.exists(train_path) and os.path.exists(test_path):
        df_train = pd.read_csv(train_path)
        df_test = pd.read_csv(test_path)
        split_source = "Official DS Train/Test Split"
        total_rows = len(df_train) + len(df_test)
    else:
        df = pd.read_csv(config["raw_path"])
        df_train, df_test = train_test_split(df, test_size=0.2, random_state=random_state)
        split_source = "Auto 80/20 Split"
        total_rows = len(df)

    return df_train, df_test, total_rows, split_source


def train_single_service(service_key: str, cv: int = 3, random_state: int = 42) -> dict:
    config = get_service_config(service_key)
    print("\n" + "=" * 68)
    print(f"MEMPROSES LAYANAN (2-LAYER): {config['name'].upper()}")
    print("=" * 68)

    num_cols = config["layer2_numeric_features"]
    cat_cols = config["layer2_categorical_features"]
    feature_cols = num_cols + cat_cols
    target = config["target"]
    min_cap = config["layer2_min_cap"]
    max_cap = config["layer2_max_cap"]
    alpha = config["layer2_alpha"]

    df_train, df_test, total_rows, split_source = load_train_test_frames(
        config, random_state=random_state
    )
    print(f"Sumber Split: {split_source} | Total: {total_rows} | Train: {len(df_train)} | Test: {len(df_test)}")

    # Hitung Layer 1 (Harga Awal SOP) secara deterministik
    base_train = compute_layer1_series(service_key, df_train)
    base_test = compute_layer1_series(service_key, df_test)

    y_total_train = df_train[target].to_numpy(dtype=float)
    y_total_test = df_test[target].to_numpy(dtype=float)
    y_delta_train = y_total_train - base_train

    X_train = df_train[feature_cols]
    X_test = df_test[feature_cols]

    base_only_mae = mean_absolute_error(y_total_test, base_test)
    print(f"Baseline Layer 1 Saja (Tanpa ML) -> MAE: Rp {base_only_mae:,.2f}")

    preprocessor = build_preprocessor(num_cols, cat_cols)

    # Evaluasi 3 model kandidat pada target Layer 2 (delta_rp)
    print("Mengevaluasi model kandidat Layer 2 (Aditif Terbatas)...")
    df_eval, _ = evaluate_candidate_models(
        preprocessor=preprocessor,
        X_train=X_train,
        X_test=X_test,
        y_delta_train=y_delta_train,
        y_total_test=y_total_test,
        base_test=base_test,
        min_cap=min_cap,
        max_cap=max_cap,
        alpha=alpha,
        random_state=random_state,
    )
    baseline_metrics = []
    for _, row in df_eval.iterrows():
        print(
            f"-> {row['Model']:18} | Total MAE: Rp {row['Total MAE (Rp)']:,.2f} | "
            f"RMSE: Rp {row['Total RMSE (Rp)']:,.2f} | R2: {row['Total R2']}"
        )
        baseline_metrics.append(row.to_dict())

    # Side Quest: Pengujian Data Balancing pada target Layer 2
    balancing_info = None
    if os.path.exists(config["balanced_path"]):
        print("[Side Quest] Menguji Pengaruh Data Balancing pada Layer 2...")
        df_bal = pd.read_csv(config["balanced_path"])
        base_bal = compute_layer1_series(service_key, df_bal)
        y_delta_bal = df_bal[target].to_numpy(dtype=float) - base_bal
        X_bal = df_bal[feature_cols]

        rf_bal_pipe = Pipeline(steps=[
            ("preprocessor", build_preprocessor(num_cols, cat_cols)),
            ("regressor", RandomForestRegressor(n_estimators=100, random_state=random_state)),
        ])
        rf_bal_pipe.fit(X_bal, y_delta_bal)

        pred_delta_bal = apply_layer2_guardrail(
            rf_bal_pipe.predict(X_test), min_cap, max_cap, alpha=alpha
        )
        pred_total_bal = base_test + pred_delta_bal
        mae_bal = mean_absolute_error(y_total_test, pred_total_bal)
        r2_bal = r2_score(y_total_test, pred_total_bal)

        rf_orig_row = df_eval[df_eval["Model"] == "Random Forest"].iloc[0]
        balancing_info = {
            "Layanan": config["name"],
            "Ukuran Train Asli": int(len(X_train)),
            "Ukuran Balanced": int(len(X_bal)),
            "Total MAE Asli (Rp)": float(rf_orig_row["Total MAE (Rp)"]),
            "Total MAE Balanced (Rp)": round(float(mae_bal), 2),
            "R2 Asli": float(rf_orig_row["Total R2"]),
            "R2 Balanced": round(float(r2_bal), 4),
            "Efek Balancing": (
                "Meningkat"
                if mae_bal < rf_orig_row["Total MAE (Rp)"]
                else "Tidak Meningkat (Train Asli Optimal)"
            ),
        }
        print(f"  RF Asli     -> Total MAE: Rp {rf_orig_row['Total MAE (Rp)']:,.2f} | R2: {rf_orig_row['Total R2']}")
        print(f"  RF Balanced -> Total MAE: Rp {mae_bal:,.2f} | R2: {r2_bal:.4f}")

    # Hyperparameter Tuning Random Forest Layer 2
    print("Melakukan Hyperparameter Tuning (GridSearchCV) Layer 2...")
    best_pipe, best_params = tune_random_forest(
        preprocessor, X_train, y_delta_train, cv=cv, random_state=random_state
    )
    tuned_delta = apply_layer2_guardrail(best_pipe.predict(X_test), min_cap, max_cap, alpha=alpha)
    tuned_total_pred = base_test + tuned_delta

    tuned_mae = mean_absolute_error(y_total_test, tuned_total_pred)
    tuned_rmse = float(np.sqrt(mean_squared_error(y_total_test, tuned_total_pred)))
    tuned_r2 = r2_score(y_total_test, tuned_total_pred)

    # Statistik bobot kontribusi Layer 2 terhadap total harga prediksi
    share_pct = np.where(tuned_total_pred > 0, (tuned_delta / tuned_total_pred) * 100.0, 0.0)

    print(f"Best Params: {best_params}")
    print(f"Tuned 2-Layer | Total MAE: Rp {tuned_mae:,.2f} | RMSE: Rp {tuned_rmse:,.2f} | R2: {tuned_r2:.4f}")
    print(f"Rata-rata Porsi Layer 2: {share_pct.mean():.2f}% (Maks: {share_pct.max():.2f}%)")

    model_path = config["model_path"]
    joblib.dump(best_pipe, model_path)
    print(f"Artefak model Layer 2 tersimpan di: {model_path}")

    return {
        "service_key": service_key,
        "service_name": config["name"],
        "architecture": "2-Layer Additive Bounded (SOP Base + ML Delta)",
        "model_file": model_path,
        "split_source": split_source,
        "layer1_features": config["layer1_features"],
        "layer2_features": {
            "numeric": num_cols,
            "categorical": cat_cols,
        },
        "guardrail": {
            "alpha": alpha,
            "min_cap_rp": min_cap,
            "max_cap_rp": max_cap,
            "min_total_price_rp": config["min_total_price"],
            "round_unit_rp": config["round_unit"],
        },
        "layer1_only_mae_rp": round(float(base_only_mae), 2),
        "baseline_comparison": baseline_metrics,
        "best_algorithm": "Tuned Random Forest Regressor (Layer 2)",
        "best_params": best_params,
        "metrics": {
            "Total_MAE": round(float(tuned_mae), 2),
            "Total_RMSE": round(float(tuned_rmse), 2),
            "Total_R2": round(float(tuned_r2), 4),
            "Avg_Layer2_Share_Pct": round(float(share_pct.mean()), 2),
        },
        "balancing_info": balancing_info,
    }


def train_all(cv: int = 3, random_state: int = 42):
    print("=== MEMULAI PELATIHAN ARSITEKTUR 2-LAYER (3 LAYANAN) ===")
    services_summary = {}
    balancing_summaries = []

    for s_key in SERVICE_CONFIGS.keys():
        result = train_single_service(s_key, cv=cv, random_state=random_state)
        services_summary[s_key] = result
        if result["balancing_info"]:
            balancing_summaries.append(result["balancing_info"])

    with open(METADATA_PATH, "w", encoding="utf-8") as f:
        json.dump(
            {
                "project": "Smart Pricing Predictor V2 - Arsitektur 2-Layer (UMKM disuruhsuruh)",
                "updated_at": datetime.now().isoformat(),
                "team": "A26-CS031",
                "excluded_services": EXCLUDED_SERVICES,
                "services": services_summary,
                "side_quest_balancing_summary": balancing_summaries,
            },
            f,
            indent=4,
        )
    print(f"\nMetadata 2-Layer berhasil disimpan di: {METADATA_PATH}")
    print("Seluruh model Layer 2 (3 layanan) berhasil dilatih dan diekspor!")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Pelatihan Model 2-Layer UMKM disuruhsuruh")
    parser.add_argument(
        "--service",
        type=str,
        default="all",
        choices=list(SERVICE_CONFIGS.keys()) + ["all"],
        help="Layanan yang akan dilatih (default: all)",
    )
    args = parser.parse_args()

    if args.service == "all":
        train_all()
    else:
        train_single_service(args.service)
