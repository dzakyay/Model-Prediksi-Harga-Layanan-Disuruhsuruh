"""
Modul Pipeline Preprocessing Data untuk Fitur Layer 2 menggunakan Scikit-Learn.
Menangani kondisi ketika fitur numerik Layer 2 kosong (misal pada Motor & Mobil).
"""

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder


def build_preprocessor(numeric_features: list, categorical_features: list) -> ColumnTransformer:
    """
    Membangun scikit-learn ColumnTransformer otomatis untuk Layer 2:
    - Fitur numerik (jika ada): SimpleImputer (median) + StandardScaler
    - Fitur kategorikal (jika ada): SimpleImputer (most_frequent) + OneHotEncoder (handle_unknown='ignore')
    """
    transformers = []

    if numeric_features:
        numeric_transformer = Pipeline(steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ])
        transformers.append(("num", numeric_transformer, numeric_features))

    if categorical_features:
        categorical_transformer = Pipeline(steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ])
        transformers.append(("cat", categorical_transformer, categorical_features))

    if not transformers:
        raise ValueError("Minimal harus ada satu fitur numerik atau kategorikal untuk Layer 2.")

    return ColumnTransformer(transformers=transformers)
