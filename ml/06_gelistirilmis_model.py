import pandas as pd
import numpy as np
import joblib

from pathlib import Path
from time import perf_counter

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

from sklearn.ensemble import RandomForestRegressor


# ============================================================
# 1. DOSYA YOLLARI
# ============================================================

PROJE_DIZINI = Path(__file__).resolve().parent

VERI_DOSYASI = (
    PROJE_DIZINI
    / "data"
    / "processed"
    / "used_cars_features.csv"
)

ESKI_MODEL_DOSYASI = (
    PROJE_DIZINI
    / "models"
    / "en_iyi_fiyat_modeli.joblib"
)

MODEL_DIZINI = PROJE_DIZINI / "models"
RAPOR_DIZINI = PROJE_DIZINI / "reports"

MODEL_DIZINI.mkdir(parents=True, exist_ok=True)
RAPOR_DIZINI.mkdir(parents=True, exist_ok=True)


# ============================================================
# 2. VERİ SETİNİ OKUMA
# ============================================================

print("=" * 65)
print("GELİŞTİRİLMİŞ ARAÇ FİYAT TAHMİN MODELİ")
print("=" * 65)

if not VERI_DOSYASI.exists():
    raise FileNotFoundError(
        "Özellik mühendisliği veri seti bulunamadı. "
        "Önce 05_ozellik_muhendisligi.py dosyasını çalıştırın."
    )

if not ESKI_MODEL_DOSYASI.exists():
    raise FileNotFoundError(
        "Önceki model bulunamadı. "
        "04_model_egitimi.py dosyasını kontrol edin."
    )

df = pd.read_csv(VERI_DOSYASI)

print("\nVeri seti boyutu:", df.shape)


# ============================================================
# 3. ÖZELLİKLERİ VE HEDEF DEĞİŞKENİ BELİRLEME
# ============================================================

HEDEF = "price"

ozellikler = [
    "brand",
    "model",
    "model_year",
    "milage",
    "fuel_type",
    "engine",
    "transmission",
    "accident",
    "clean_title",
    "vehicle_age",
    "engine_liters",
    "engine_hp"
]

X = df[ozellikler].copy()
y = pd.to_numeric(df[HEDEF], errors="coerce")

sayisal_sutunlar = [
    "model_year",
    "milage",
    "vehicle_age",
    "engine_liters",
    "engine_hp"
]

kategorik_sutunlar = [
    "brand",
    "model",
    "fuel_type",
    "engine",
    "transmission",
    "accident",
    "clean_title"
]

for sutun in sayisal_sutunlar:
    X[sutun] = pd.to_numeric(
        X[sutun],
        errors="coerce"
    )

X = X.replace([np.inf, -np.inf], np.nan)

gecerli = y.notna() & (y > 0)

X = X.loc[gecerli].copy()
y = y.loc[gecerli].copy()

print("Geçerli kayıt sayısı:", len(X))


# ============================================================
# 4. EĞİTİM VE TEST VERİSİNİ AYIRMA
# ============================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

print("\nEğitim kayıt sayısı:", len(X_train))
print("Test kayıt sayısı:", len(X_test))


# ============================================================
# 5. VERİ ÖN İŞLEME
# ============================================================

sayisal_islem = Pipeline(
    steps=[
        (
            "eksik_deger",
            SimpleImputer(strategy="median")
        )
    ]
)

kategorik_islem = Pipeline(
    steps=[
        (
            "eksik_deger",
            SimpleImputer(strategy="most_frequent")
        ),
        (
            "kodlama",
            OneHotEncoder(
                handle_unknown="ignore",
                sparse_output=True
            )
        )
    ]
)

on_isleme = ColumnTransformer(
    transformers=[
        (
            "sayisal",
            sayisal_islem,
            sayisal_sutunlar
        ),
        (
            "kategorik",
            kategorik_islem,
            kategorik_sutunlar
        )
    ]
)


# ============================================================
# 6. GELİŞTİRİLMİŞ RANDOM FOREST MODELİ
# ============================================================

algoritma = RandomForestRegressor(
    n_estimators=300,
    min_samples_leaf=2,
    max_features=0.8,
    random_state=42,
    n_jobs=-1
)

model = Pipeline(
    steps=[
        ("on_isleme", on_isleme),
        ("algoritma", algoritma)
    ]
)


# ============================================================
# 7. MODEL EĞİTİMİ
# ============================================================

print("\n" + "=" * 65)
print("GELİŞTİRİLMİŞ MODEL EĞİTİLİYOR")
print("=" * 65)

baslangic = perf_counter()

model.fit(X_train, y_train)

egitim_suresi = perf_counter() - baslangic

print(f"\nEğitim süresi: {egitim_suresi:.2f} saniye")


# ============================================================
# 8. TAHMİN VE PERFORMANS METRİKLERİ
# ============================================================

tahminler = model.predict(X_test)

mae = mean_absolute_error(
    y_test,
    tahminler
)

mse = mean_squared_error(
    y_test,
    tahminler
)

rmse = np.sqrt(mse)

r2 = r2_score(
    y_test,
    tahminler
)

print("\nGELİŞTİRİLMİŞ MODEL SONUÇLARI")
print("-" * 65)

print(f"MAE:  {mae:,.2f} $")
print(f"MSE:  {mse:,.2f}")
print(f"RMSE: {rmse:,.2f} $")
print(f"R²:   {r2:.4f}")


# ============================================================
# 9. ESKİ MODEL İLE KARŞILAŞTIRMA
# ============================================================

print("\n" + "=" * 65)
print("ESKİ VE YENİ MODEL KARŞILAŞTIRMASI")
print("=" * 65)

eski_model = joblib.load(ESKI_MODEL_DOSYASI)

eski_ozellikler = [
    "brand",
    "model",
    "model_year",
    "milage",
    "fuel_type",
    "engine",
    "transmission",
    "accident",
    "clean_title"
]

eski_tahminler = eski_model.predict(
    X_test[eski_ozellikler]
)

eski_mae = mean_absolute_error(
    y_test,
    eski_tahminler
)

eski_rmse = np.sqrt(
    mean_squared_error(
        y_test,
        eski_tahminler
    )
)

eski_r2 = r2_score(
    y_test,
    eski_tahminler
)

karsilastirma = pd.DataFrame([
    {
        "Model": "Eski Random Forest",
        "MAE": eski_mae,
        "RMSE": eski_rmse,
        "R2": eski_r2
    },
    {
        "Model": "Geliştirilmiş Random Forest",
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2
    }
])

print(
    karsilastirma.to_string(
        index=False,
        formatters={
            "MAE": lambda x: f"{x:,.2f}",
            "RMSE": lambda x: f"{x:,.2f}",
            "R2": lambda x: f"{x:.4f}"
        }
    )
)

if eski_mae > 0:
    iyilesme = (
        (eski_mae - mae) / eski_mae
    ) * 100

    print(f"\nMAE değişimi: %{iyilesme:.2f}")

    if iyilesme > 0:
        print("Sonuç: Yeni modelin MAE değeri iyileşti.")
    elif iyilesme < 0:
        print("Sonuç: Yeni modelin MAE değeri kötüleşti.")
    else:
        print("Sonuç: MAE değerleri aynı.")


# ============================================================
# 10. MODELİ KAYDETME
# ============================================================

model_dosyasi = (
    MODEL_DIZINI
    / "gelistirilmis_fiyat_modeli.joblib"
)

joblib.dump(
    model,
    model_dosyasi
)

print("\nModel kaydedildi:")
print(model_dosyasi)


# ============================================================
# 11. KARŞILAŞTIRMA RAPORUNU KAYDETME
# ============================================================

rapor_dosyasi = (
    RAPOR_DIZINI
    / "gelistirilmis_model_karsilastirma.csv"
)

karsilastirma.to_csv(
    rapor_dosyasi,
    index=False
)

print("\nKarşılaştırma raporu kaydedildi:")
print(rapor_dosyasi)


# ============================================================
# 12. GERÇEK VE TAHMİN EDİLEN FİYATLARI KAYDETME
# ============================================================

tahmin_raporu = pd.DataFrame({
    "Gercek_Fiyat": y_test.values,
    "Tahmin_Edilen_Fiyat": tahminler,
    "Mutlak_Hata": np.abs(
        y_test.values - tahminler
    )
})

tahmin_dosyasi = (
    RAPOR_DIZINI
    / "gelistirilmis_model_tahminleri.csv"
)

tahmin_raporu.to_csv(
    tahmin_dosyasi,
    index=False
)

print("\nTahmin raporu kaydedildi:")
print(tahmin_dosyasi)


# ============================================================
# 13. SONUÇ
# ============================================================

print("\n" + "=" * 65)
print("GELİŞTİRİLMİŞ MODEL EĞİTİMİ TAMAMLANDI")
print("=" * 65)

print("Model dosyası:", model_dosyasi)
print("Karşılaştırma dosyası:", rapor_dosyasi)
print("Tahmin dosyası:", tahmin_dosyasi)