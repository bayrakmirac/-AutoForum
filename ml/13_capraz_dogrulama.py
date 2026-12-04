
import pandas as pd
import numpy as np
import joblib

from pathlib import Path

from sklearn.model_selection import KFold, cross_validate
from sklearn.metrics import make_scorer, mean_absolute_error
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder

BASE_DIR = Path(__file__).resolve().parent

DATA_PATH = BASE_DIR / "data" / "processed" / "used_cars_features.csv"
MODEL_DIR = BASE_DIR / "models"
REPORT_DIR = BASE_DIR / "reports"

REPORT_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(DATA_PATH)

print("=" * 65)
print("EXTRA TREES CAPRAZ DOGRULAMA")
print("=" * 65)

print("\nVeri seti boyutu:", df.shape)

numeric_features = [
    "model_year",
    "milage",
    "vehicle_age",
    "engine_liters",
    "engine_hp"
]

categorical_features = [
    "brand",
    "model",
    "fuel_type",
    "engine",
    "transmission",
    "accident",
    "clean_title"
]

features = numeric_features + categorical_features

X = df[features]
y = df["price"]

numeric_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median"))
])

categorical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer(
    transformers=[
        ("num", numeric_transformer, numeric_features),
        ("cat", categorical_transformer, categorical_features)
    ]
)

model = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("model", ExtraTreesRegressor(
        n_estimators=300,
        min_samples_leaf=2,
        max_features=0.8,
        random_state=42,
        n_jobs=-1
    ))
])

cv = KFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

scoring = {
    "mae": make_scorer(
        mean_absolute_error,
        greater_is_better=False
    ),
    "neg_mse": "neg_mean_squared_error",
    "r2": "r2"
}

print("\n5 katli capraz dogrulama basliyor...")

cv_results = cross_validate(
    model,
    X,
    y,
    cv=cv,
    scoring=scoring,
    n_jobs=1,
    return_train_score=False
)

mae_scores = -cv_results["test_mae"]
rmse_scores = np.sqrt(-cv_results["test_neg_mse"])
r2_scores = cv_results["test_r2"]

results = pd.DataFrame({
    "Kat": np.arange(1, 6),
    "MAE": mae_scores,
    "RMSE": rmse_scores,
    "R2": r2_scores
})

print("\nKAT BAZINDA SONUCLAR")
print(results.to_string(index=False))

summary = pd.DataFrame({
    "Metrik": ["MAE", "RMSE", "R2"],
    "Ortalama": [
        mae_scores.mean(),
        rmse_scores.mean(),
        r2_scores.mean()
    ],
    "Standart_Sapma": [
        mae_scores.std(),
        rmse_scores.std(),
        r2_scores.std()
    ]
})

print("\nGENEL CAPRAZ DOGRULAMA SONUCLARI")
print(summary.to_string(index=False))

results.to_csv(
    REPORT_DIR / "capraz_dogrulama_kat_sonuclari.csv",
    index=False,
    encoding="utf-8-sig"
)

summary.to_csv(
    REPORT_DIR / "capraz_dogrulama_ozeti.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\nRaporlar kaydedildi.")