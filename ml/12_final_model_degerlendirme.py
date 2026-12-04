

import pandas as pd
import numpy as np
import joblib

from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

BASE_DIR = Path(__file__).resolve().parent

DATA_PATH = BASE_DIR / "data" / "processed" / "used_cars_features.csv"
MODEL_DIR = BASE_DIR / "models"
REPORT_DIR = BASE_DIR / "reports"

EXTRA_TREES_PATH = MODEL_DIR / "algoritma_karsilastirmasi_en_iyi_model.joblib"
OPTIMIZED_RF_PATH = MODEL_DIR / "optimize_edilmis_fiyat_modeli.joblib"

REPORT_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(DATA_PATH)

print("Veri seti boyutu:", df.shape)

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

print("Eğitim kayıtları:", len(X_train))
print("Test kayıtları:", len(X_test))

if not EXTRA_TREES_PATH.exists():
    raise FileNotFoundError("Extra Trees modeli bulunamadı.")

if not OPTIMIZED_RF_PATH.exists():
    raise FileNotFoundError("Optimize Random Forest modeli bulunamadı.")

extra_trees_model = joblib.load(EXTRA_TREES_PATH)
optimized_rf_model = joblib.load(OPTIMIZED_RF_PATH)

predictions = {
    "Extra Trees": extra_trees_model.predict(X_test),
    "Optimize Random Forest": optimized_rf_model.predict(X_test)
}

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import HistGradientBoostingRegressor

numeric_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median"))
])

categorical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(
        handle_unknown="ignore",
        sparse_output=False
    ))
])

preprocessor = ColumnTransformer(
    transformers=[
        ("num", numeric_transformer, numeric_features),
        ("cat", categorical_transformer, categorical_features)
    ],
    sparse_threshold=0
)

hist_model = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("model", HistGradientBoostingRegressor(
        max_iter=150,
        learning_rate=0.05,
        max_leaf_nodes=15,
        l2_regularization=1.0,
        random_state=42
    ))
])

print("HistGradientBoosting modeli eğitiliyor...")

hist_model.fit(X_train, y_train)

predictions["HistGradientBoosting"] = hist_model.predict(X_test)

results = []

for model_name, predicted_values in predictions.items():

    mae = mean_absolute_error(y_test, predicted_values)
    mse = mean_squared_error(y_test, predicted_values)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_test, predicted_values)

    mape = np.mean(
        np.abs((y_test.to_numpy() - predicted_values) / y_test.to_numpy())
    ) * 100

    results.append({
        "Model": model_name,
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2,
        "MAPE": mape
    })

comparison = pd.DataFrame(results)

comparison = comparison.sort_values(
    by="MAE",
    ascending=True
).reset_index(drop=True)

print("\nGENEL MODEL KARŞILAŞTIRMASI")
print(comparison.to_string(index=False))

best_model_name = comparison.iloc[0]["Model"]

print("\nMAE METRİĞİNE GÖRE EN İYİ MODEL:", best_model_name)

price_groups = [
    (0, 20000, "0-20 Bin Dolar"),
    (20000, 50000, "20-50 Bin Dolar"),
    (50000, 100000, "50-100 Bin Dolar"),
    (100000, float("inf"), "100 Bin Dolar Üzeri")
]

group_results = []

for model_name, predicted_values in predictions.items():

    temp = pd.DataFrame({
        "Gercek_Fiyat": y_test.to_numpy(),
        "Tahmin_Fiyat": predicted_values
    })

    temp["Mutlak_Hata"] = np.abs(
        temp["Gercek_Fiyat"] - temp["Tahmin_Fiyat"]
    )

    temp["Yuzdesel_Hata"] = (
        temp["Mutlak_Hata"] / temp["Gercek_Fiyat"]
    ) * 100

    for lower, upper, group_name in price_groups:

        group = temp[
            (temp["Gercek_Fiyat"] >= lower) &
            (temp["Gercek_Fiyat"] < upper)
        ]

        if len(group) == 0:
            continue

        group_results.append({
            "Model": model_name,
            "Fiyat_Grubu": group_name,
            "Arac_Sayisi": len(group),
            "MAE": group["Mutlak_Hata"].mean(),
            "MAPE": group["Yuzdesel_Hata"].mean()
        })

group_comparison = pd.DataFrame(group_results)

print("\nFİYAT GRUPLARINA GÖRE MODEL PERFORMANSI")
print(group_comparison.to_string(index=False))

best_predictions = predictions[best_model_name]

prediction_report = pd.DataFrame({
    "Gercek_Fiyat": y_test.to_numpy(),
    "Tahmin_Fiyat": best_predictions
})

prediction_report["Mutlak_Hata"] = np.abs(
    prediction_report["Gercek_Fiyat"] -
    prediction_report["Tahmin_Fiyat"]
)

prediction_report["Yuzdesel_Hata"] = (
    prediction_report["Mutlak_Hata"] /
    prediction_report["Gercek_Fiyat"]
) * 100

prediction_report.to_csv(
    REPORT_DIR / "nihai_model_tahminleri.csv",
    index=False,
    encoding="utf-8-sig"
)

comparison.to_csv(
    REPORT_DIR / "nihai_model_karsilastirmasi.csv",
    index=False,
    encoding="utf-8-sig"
)

group_comparison.to_csv(
    REPORT_DIR / "nihai_fiyat_grubu_analizi.csv",
    index=False,
    encoding="utf-8-sig"
)

best_models = {
    "Extra Trees": extra_trees_model,
    "Optimize Random Forest": optimized_rf_model,
    "HistGradientBoosting": hist_model
}

best_model = best_models[best_model_name]

joblib.dump(
    best_model,
    MODEL_DIR / "nihai_fiyat_tahmin_modeli.joblib"
)

print("\nNİHAİ DEĞERLENDİRME TAMAMLANDI")
print("Seçilen model:", best_model_name)
print("Raporlar ve model başarıyla kaydedildi.")
