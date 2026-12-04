# ============================================================
# 10 - MODEL OPTİMİZASYONU
# AutoForum - İkinci El Araç Fiyat Tahmini
# ============================================================

import pandas as pd
import numpy as np
import time
import joblib

from pathlib import Path

from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# ------------------------------------------------------------
# 1. DOSYA YOLLARI
# ------------------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent

DATA_PATH = BASE_DIR / "data" / "processed" / "used_cars_features.csv"
MODEL_DIR = BASE_DIR / "models"
REPORT_DIR = BASE_DIR / "reports"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)


# ------------------------------------------------------------
# 2. VERİ SETİNİ YÜKLEME
# ------------------------------------------------------------

print("=" * 65)
print("RANDOM FOREST MODEL OPTİMİZASYONU")
print("=" * 65)

df = pd.read_csv(DATA_PATH)

print("\nVeri seti boyutu:", df.shape)


# ------------------------------------------------------------
# 3. ÖZELLİKLER VE HEDEF DEĞİŞKEN
# ------------------------------------------------------------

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


# ------------------------------------------------------------
# 4. EĞİTİM VE TEST VERİLERİNİ AYIRMA
# ------------------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

print("\nEğitim kayıtları:", len(X_train))
print("Test kayıtları:", len(X_test))


# ------------------------------------------------------------
# 5. VERİ ÖN İŞLEME
# ------------------------------------------------------------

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


# ------------------------------------------------------------
# 6. BAŞLANGIÇ MODELİ
# ------------------------------------------------------------

baseline_model = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("model", RandomForestRegressor(
        n_estimators=300,
        min_samples_leaf=2,
        max_features=0.8,
        random_state=42,
        n_jobs=-1
    ))
])

print("\nBaşlangıç modeli eğitiliyor...")

baseline_model.fit(X_train, y_train)

baseline_predictions = baseline_model.predict(X_test)


# ------------------------------------------------------------
# 7. PARAMETRE ARAMA ALANI
# ------------------------------------------------------------

param_distributions = {
    "model__n_estimators": [200, 300, 400, 500],
    "model__max_depth": [None, 10, 20, 30],
    "model__min_samples_split": [2, 5, 10],
    "model__min_samples_leaf": [1, 2, 4],
    "model__max_features": [0.6, 0.8, 1.0, "sqrt"]
}


# ------------------------------------------------------------
# 8. RANDOMIZED SEARCH İLE OPTİMİZASYON
# ------------------------------------------------------------

print("\nParametre optimizasyonu başlıyor...")
print("Bu işlem birkaç dakika sürebilir.")

random_search = RandomizedSearchCV(
    estimator=baseline_model,
    param_distributions=param_distributions,
    n_iter=12,
    scoring="neg_mean_absolute_error",
    cv=3,
    random_state=42,
    n_jobs=-1,
    verbose=1
)

start_time = time.time()

random_search.fit(X_train, y_train)

training_time = time.time() - start_time

best_model = random_search.best_estimator_


# ------------------------------------------------------------
# 9. TEST VERİSİ ÜZERİNDE TAHMİN
# ------------------------------------------------------------

optimized_predictions = best_model.predict(X_test)


# ------------------------------------------------------------
# 10. PERFORMANS METRİKLERİ
# ------------------------------------------------------------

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


baseline_metrics = calculate_metrics(
    y_test,
    baseline_predictions
)

optimized_metrics = calculate_metrics(
    y_test,
    optimized_predictions
)


# ------------------------------------------------------------
# 11. SONUÇLARI YAZDIRMA
# ------------------------------------------------------------

print("\n" + "=" * 65)
print("OPTİMİZASYON SONUÇLARI")
print("=" * 65)

print("\nEN İYİ PARAMETRELER:")

for parameter, value in random_search.best_params_.items():
    print(f"{parameter}: {value}")

print("\nEn iyi çapraz doğrulama MAE:")
print(f"{-random_search.best_score_:,.2f} $")

print("\nBAŞLANGIÇ MODELİ:")
print(f"MAE:  {baseline_metrics['MAE']:,.2f} $")
print(f"RMSE: {baseline_metrics['RMSE']:,.2f} $")
print(f"R²:   {baseline_metrics['R2']:.4f}")
print(f"MAPE: %{baseline_metrics['MAPE']:.2f}")

print("\nOPTİMİZE EDİLMİŞ MODEL:")
print(f"MAE:  {optimized_metrics['MAE']:,.2f} $")
print(f"RMSE: {optimized_metrics['RMSE']:,.2f} $")
print(f"R²:   {optimized_metrics['R2']:.4f}")
print(f"MAPE: %{optimized_metrics['MAPE']:.2f}")

print(f"\nOptimizasyon süresi: {training_time:.2f} saniye")


# ------------------------------------------------------------
# 12. MODEL KARŞILAŞTIRMA RAPORU
# ------------------------------------------------------------

comparison = pd.DataFrame([
    {
        "Model": "Başlangıç Random Forest",
        **baseline_metrics
    },
    {
        "Model": "Optimize Edilmiş Random Forest",
        **optimized_metrics
    }
])

print("\nMODEL KARŞILAŞTIRMA TABLOSU:")
print(comparison.to_string(index=False))


# ------------------------------------------------------------
# 13. MAE İYİLEŞME ORANI
# ------------------------------------------------------------

improvement = (
    (baseline_metrics["MAE"] - optimized_metrics["MAE"])
    / baseline_metrics["MAE"]
) * 100

print("\nMAE DEĞİŞİMİ:")

if improvement > 0:
    print(f"MAE %{improvement:.2f} oranında iyileşti.")
elif improvement < 0:
    print(f"MAE %{abs(improvement):.2f} oranında kötüleşti.")
else:
    print("MAE değerinde değişiklik olmadı.")


# ------------------------------------------------------------
# 14. MODELİ VE RAPORU KAYDETME
# ------------------------------------------------------------

model_path = MODEL_DIR / "optimize_edilmis_fiyat_modeli.joblib"

report_path = REPORT_DIR / "model_optimizasyon_sonuclari.csv"

joblib.dump(best_model, model_path)

comparison.to_csv(
    report_path,
    index=False,
    encoding="utf-8-sig"
)

print("\nOPTİMİZASYON TAMAMLANDI.")

print("\nKaydedilen model:")
print(model_path)

print("\nKaydedilen karşılaştırma raporu:")
print(report_path)

print("\n" + "=" * 65)