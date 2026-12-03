import pandas as pd
import numpy as np
import joblib

from pathlib import Path
from time import perf_counter

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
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

MODEL_DIZINI = PROJE_DIZINI / "models"
RAPOR_DIZINI = PROJE_DIZINI / "reports"

MODEL_DIZINI.mkdir(parents=True, exist_ok=True)
RAPOR_DIZINI.mkdir(parents=True, exist_ok=True)


# ============================================================
# 2. VERİ SETİNİ OKUMA
# ============================================================

print("=" * 70)
print("MODEL STRATEJİLERİ KARŞILAŞTIRMASI")
print("=" * 70)

df = pd.read_csv(VERI_DOSYASI)

print("\nVeri seti boyutu:", df.shape)


# ============================================================
# 3. ÖZELLİKLERİ BELİRLEME
# ============================================================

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

X = df[ozellikler].copy()

y = pd.to_numeric(
    df["price"],
    errors="coerce"
)

for sutun in sayisal_sutunlar:
    X[sutun] = pd.to_numeric(
        X[sutun],
        errors="coerce"
    )

X = X.replace(
    [np.inf, -np.inf],
    np.nan
)

gecerli = y.notna() & (y > 0)

X = X.loc[gecerli].copy()
y = y.loc[gecerli].copy()


# ============================================================
# 4. EĞİTİM VE TEST AYRIMI
# ============================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

print("\nEğitim kayıtları:", len(X_train))
print("Test kayıtları:", len(X_test))


# ============================================================
# 5. ORTAK ÖN İŞLEME
# ============================================================

def on_isleme_olustur():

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

    return ColumnTransformer(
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
# 6. RANDOM FOREST MODELİ OLUŞTURMA
# ============================================================

def model_olustur():

    return Pipeline(
        steps=[
            ("on_isleme", on_isleme_olustur()),

            (
                "algoritma",
                RandomForestRegressor(
                    n_estimators=300,
                    min_samples_leaf=2,
                    max_features=0.8,
                    random_state=42,
                    n_jobs=-1
                )
            )
        ]
    )


# ============================================================
# 7. MODELLERİ TANIMLAMA
# ============================================================

modeller = {

    "Orijinal Fiyat Modeli": model_olustur(),

    "Aykırı Değer Sınırlandırılmış Model": model_olustur(),

    "Logaritmik Fiyat Modeli": TransformedTargetRegressor(
        regressor=model_olustur(),
        func=np.log1p,
        inverse_func=np.expm1
    )
}


# ============================================================
# 8. MODELLERİ EĞİTME VE DEĞERLENDİRME
# ============================================================

sonuclar = []
egitilmis_modeller = {}

for model_adi, model in modeller.items():

    print("\n" + "=" * 70)
    print("EĞİTİLEN MODEL:", model_adi)
    print("=" * 70)

    egitim_hedefi = y_train.copy()

    # İkinci modelde yalnızca eğitim fiyatlarını sınırlandır.
    if model_adi == "Aykırı Değer Sınırlandırılmış Model":

        ust_sinir = y_train.quantile(0.99)

        egitim_hedefi = y_train.clip(
            upper=ust_sinir
        )

        print(
            f"Eğitim fiyatı %99 sınırı: {ust_sinir:,.2f} $"
        )

    baslangic = perf_counter()

    model.fit(
        X_train,
        egitim_hedefi
    )

    egitim_suresi = perf_counter() - baslangic

    tahminler = model.predict(X_test)

    mae = mean_absolute_error(
        y_test,
        tahminler
    )

    rmse = np.sqrt(
        mean_squared_error(
            y_test,
            tahminler
        )
    )

    r2 = r2_score(
        y_test,
        tahminler
    )

    mape = np.mean(
        np.abs(
            (y_test.values - tahminler)
            / y_test.values
        )
    ) * 100

    sonuclar.append({
        "Model": model_adi,
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2,
        "MAPE": mape,
        "Egitim_Suresi": egitim_suresi
    })

    egitilmis_modeller[model_adi] = model

    print(f"MAE:  {mae:,.2f} $")
    print(f"RMSE: {rmse:,.2f} $")
    print(f"R²:   {r2:.4f}")
    print(f"MAPE: %{mape:.2f}")
    print(f"Eğitim süresi: {egitim_suresi:.2f} saniye")


# ============================================================
# 9. SONUÇLARI KARŞILAŞTIRMA
# ============================================================

sonuc_df = pd.DataFrame(sonuclar)

sonuc_df = sonuc_df.sort_values(
    by="MAE"
).reset_index(drop=True)

print("\n" + "=" * 70)
print("MODEL KARŞILAŞTIRMA SONUÇLARI")
print("=" * 70)

print(
    sonuc_df.to_string(
        index=False,
        formatters={
            "MAE": lambda x: f"{x:,.2f}",
            "RMSE": lambda x: f"{x:,.2f}",
            "R2": lambda x: f"{x:.4f}",
            "MAPE": lambda x: f"%{x:.2f}",
            "Egitim_Suresi": lambda x: f"{x:.2f}"
        }
    )
)


# ============================================================
# 10. MODELLERİ KAYDETME
# ============================================================

dosya_adlari = {
    "Orijinal Fiyat Modeli": "strateji_orijinal.joblib",
    "Aykırı Değer Sınırlandırılmış Model": "strateji_sinirlandirilmis.joblib",
    "Logaritmik Fiyat Modeli": "strateji_logaritmik.joblib"
}

for model_adi, model in egitilmis_modeller.items():

    model_dosyasi = (
        MODEL_DIZINI
        / dosya_adlari[model_adi]
    )

    joblib.dump(
        model,
        model_dosyasi
    )


# ============================================================
# 11. KARŞILAŞTIRMA RAPORUNU KAYDETME
# ============================================================

rapor_dosyasi = (
    RAPOR_DIZINI
    / "model_stratejileri_karsilastirma.csv"
)

sonuc_df.to_csv(
    rapor_dosyasi,
    index=False
)


# ============================================================
# 12. EN İYİ MODELİ BELİRLEME
# ============================================================

en_iyi_model_adi = sonuc_df.iloc[0]["Model"]

print("\n" + "=" * 70)
print("DENEY SONUCU")
print("=" * 70)

print("En düşük MAE değerine sahip model:")
print(en_iyi_model_adi)

print("\nKarşılaştırma raporu:")
print(rapor_dosyasi)

print("\nÜç model de başarıyla kaydedildi.")

print("\nNOT:")
print(
    "Test fiyatları değiştirilmemiştir. "
    "Tüm modeller aynı test verisi üzerinde değerlendirilmiştir."
)