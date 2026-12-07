"""
Modul Pelatihan, Evaluasi, dan Tuning Model Regresi Layer 2 (Faktor Penambah).
"""

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def _calc_rmse(y_true, y_pred) -> float:
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def get_candidate_models(random_state: int = 42) -> dict:
    """Mengembalikan daftar model kandidat untuk prediksi layer2_delta_rp."""
    return {
        "Linear Regression": LinearRegression(),
        "Decision Tree": DecisionTreeRegressor(random_state=random_state),
        "Random Forest": RandomForestRegressor(n_estimators=100, random_state=random_state),
    }


def apply_layer2_guardrail(
    pred_delta: np.ndarray,
    min_cap: float,
    max_cap: float,
    alpha: float = 1.0,
) -> np.ndarray:
    """Menerapkan bobot redaman (alpha) dan nominal guardrail [min_cap, max_cap]."""
    scaled = np.asarray(pred_delta, dtype=float) * float(alpha)
    return np.clip(scaled, min_cap, max_cap)


def evaluate_candidate_models(
    preprocessor,
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_delta_train: np.ndarray,
    y_total_test: np.ndarray,
    base_test: np.ndarray,
    min_cap: float,
    max_cap: float,
    alpha: float = 1.0,
    random_state: int = 42,
) -> tuple:
    """
    Melatih 3 kandidat model pada target layer2_delta_rp, lalu mengevaluasi
    total harga akhir (Layer 1 + Layer 2 Terbatas) terhadap total_price aktual.
    """
    candidates = get_candidate_models(random_state=random_state)
    eval_records = []
    trained_pipelines = {}
    y_delta_test = y_total_test - base_test

    for name, model in candidates.items():
        pipe = Pipeline(steps=[
            ("preprocessor", preprocessor),
            ("regressor", model),
        ])
        pipe.fit(X_train, y_delta_train)

        raw_delta_pred = pipe.predict(X_test)
        bounded_delta = apply_layer2_guardrail(raw_delta_pred, min_cap, max_cap, alpha=alpha)
        total_pred = base_test + bounded_delta

        delta_mae = mean_absolute_error(y_delta_test, bounded_delta)
        total_mae = mean_absolute_error(y_total_test, total_pred)
        total_rmse = _calc_rmse(y_total_test, total_pred)
        total_r2 = r2_score(y_total_test, total_pred)

        eval_records.append({
            "Model": name,
            "Layer2 Delta MAE (Rp)": round(float(delta_mae), 2),
            "Total MAE (Rp)": round(float(total_mae), 2),
            "Total RMSE (Rp)": round(float(total_rmse), 2),
            "Total R2": round(float(total_r2), 4),
        })
        trained_pipelines[name] = pipe

    df_eval = pd.DataFrame(eval_records).sort_values(by="Total MAE (Rp)").reset_index(drop=True)
    return df_eval, trained_pipelines


def tune_random_forest(
    preprocessor,
    X_train: pd.DataFrame,
    y_delta_train: np.ndarray,
    param_grid: dict = None,
    cv: int = 3,
    random_state: int = 42,
):
    """Menjalankan GridSearchCV untuk mencari hyperparameter terbaik Random Forest Layer 2."""
    if param_grid is None:
        param_grid = {
            "regressor__n_estimators": [50, 100],
            "regressor__max_depth": [None, 10, 20],
            "regressor__min_samples_split": [2, 5],
        }

    base_pipe = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("regressor", RandomForestRegressor(random_state=random_state)),
    ])

    grid = GridSearchCV(
        base_pipe,
        param_grid=param_grid,
        cv=cv,
        scoring="neg_mean_absolute_error",
        n_jobs=-1,
    )
    grid.fit(X_train, y_delta_train)
    return grid.best_estimator_, grid.best_params_
