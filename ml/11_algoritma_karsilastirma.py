
# ============================================================
# 11 - ALGORİTMA KARŞILAŞTIRMASI
# AutoForum - İkinci El Araç Fiyat Tahmini
# ============================================================

import pandas as pd
import numpy as np
import joblib
import time

from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder

from sklearn.ensemble import (
    RandomForestRegressor,
    ExtraTreesRegressor,
    GradientBoostingRegressor,
    HistGradientBoostingRegressor
)

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)



BASE_DIR = Path(__file__).resolve().parent

DATA_PATH = BASE_DIR / "data" / "processed" / "used_cars_features.csv"

MODEL_DIR = BASE_DIR / "models"
REPORT_DIR = BASE_DIR / "reports"

OPTIMIZED_MODEL_PATH = MODEL_DIR / "optimize_edilmis_fiyat_modeli.joblib"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)



print("=" * 70)
print("MAKİNE ÖĞRENMESİ ALGORİTMA KARŞILAŞTIRMASI")
print("=" * 70)

df = pd.read_csv(DATA_PATH)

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



X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

print("\nEğitim kayıtları:", len(X_train))
print("Test kayıtları:", len(X_test))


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



models = {

    "Random Forest": RandomForestRegressor(
        n_estimators=300,
        min_samples_leaf=2,
        max_features=0.8,
        random_state=42,
        n_jobs=-1
    ),

    "Extra Trees": ExtraTreesRegressor(
        n_estimators=300,
        min_samples_leaf=2,
        max_features=0.8,
        random_state=42,
        n_jobs=-1
    ),

    "Gradient Boosting": GradientBoostingRegressor(
        n_estimators=150,
        learning_rate=0.05,
        max_depth=3,
        random_state=42
    ),

    "HistGradientBoosting": HistGradientBoostingRegressor(
        max_iter=150,
        learning_rate=0.05,
        max_leaf_nodes=15,
        l2_regularization=1.0,
        random_state=42
    )
}


def calculate_metrics(y_true, predictions):

    mae = mean_absolute_error(y_true, predictions)

    mse = mean_squared_error(y_true, predictions)

    rmse = np.sqrt(mse)

    r2 = r2_score(y_true, predictions)

    mape = np.mean(
        np.abs((y_true - predictions) / y_true)
    ) * 100

    return {
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2,
        "MAPE": mape
    }


results = []
trained_models = {}


for model_name, algorithm in models.items():

    print("\n" + "=" * 70)
    print("EĞİTİLEN MODEL:", model_name)
    print("=" * 70)

    # HistGradientBoosting yoğun veri gerektirir.
    if model_name == "HistGradientBoosting":

        model_preprocessor = ColumnTransformer(
            transformers=[
                ("num", numeric_transformer, numeric_features),
                (
                    "cat",
                    Pipeline(steps=[
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("encoder", OneHotEncoder(
                            handle_unknown="ignore",
                            sparse_output=False
                        ))
                    ]),
                    categorical_features
                )
            ],
            sparse_threshold=0
        )

    else:
        model_preprocessor = preprocessor

    pipeline = Pipeline(steps=[
        ("preprocessor", model_preprocessor),
        ("model", algorithm)
    ])

    start_time = time.time()

    pipeline.fit(X_train, y_train)

    predictions = pipeline.predict(X_test)

    elapsed_time = time.time() - start_time

    metrics = calculate_metrics(y_test, predictions)

    print(f"MAE:  {metrics['MAE']:,.2f} $")
    print(f"RMSE: {metrics['RMSE']:,.2f} $")
    print(f"R²:   {metrics['R2']:.4f}")
    print(f"MAPE: %{metrics['MAPE']:.2f}")
    print(f"Eğitim ve tahmin süresi: {elapsed_time:.2f} saniye")

    results.append({
        "Model": model_name,
        **metrics,
        "Sure_Saniye": elapsed_time
    })

    trained_models[model_name] = pipeline


print("\n" + "=" * 70)
print("OPTİMİZE EDİLMİŞ RANDOM FOREST")
print("=" * 70)

if not OPTIMIZED_MODEL_PATH.exists():
    raise FileNotFoundError(
        "Optimize edilmiş model bulunamadı. "
        "Önce 10_model_optimizasyonu.py dosyasını çalıştırın."
    )

optimized_model = joblib.load(OPTIMIZED_MODEL_PATH)

start_time = time.time()

optimized_predictions = optimized_model.predict(X_test)

elapsed_time = time.time() - start_time

optimized_metrics = calculate_metrics(
    y_test,
    optimized_predictions
)

print(f"MAE:  {optimized_metrics['MAE']:,.2f} $")
print(f"RMSE: {optimized_metrics['RMSE']:,.2f} $")
print(f"R²:   {optimized_metrics['R2']:.4f}")
print(f"MAPE: %{optimized_metrics['MAPE']:.2f}")

results.append({
    "Model": "Optimize Edilmiş Random Forest",
    **optimized_metrics,
    "Sure_Saniye": elapsed_time
})

trained_models["Optimize Edilmiş Random Forest"] = optimized_model



comparison = pd.DataFrame(results)

comparison = comparison.sort_values(
    by="MAE",
    ascending=True
).reset_index(drop=True)

print("\n" + "=" * 70)
print("ALGORİTMA KARŞILAŞTIRMA SONUÇLARI")
print("=" * 70)

print(comparison.to_string(index=False))



best_model_name = comparison.iloc[0]["Model"]

best_model = trained_models[best_model_name]

best_mae = comparison.iloc[0]["MAE"]

print("\n" + "=" * 70)
print("KARŞILAŞTIRMA SONUCU")
print("=" * 70)

print("En düşük MAE değerine sahip model:", best_model_name)
print(f"En düşük MAE: {best_mae:,.2f} $")


best_model_path = MODEL_DIR / "algoritma_karsilastirmasi_en_iyi_model.joblib"

joblib.dump(best_model, best_model_path)

print("\nEn iyi model kaydedildi:")
print(best_model_path)



report_path = REPORT_DIR / "algoritma_karsilastirma_sonuclari.csv"

comparison.to_csv(
    report_path,
    index=False,
    encoding="utf-8-sig"
)

print("\nKarşılaştırma raporu kaydedildi:")
print(report_path)


print("\n" + "=" * 70)
print("ALGORİTMA KARŞILAŞTIRMASI TAMAMLANDI")
print("=" * 70)
