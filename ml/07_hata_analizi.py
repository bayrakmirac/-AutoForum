import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt

from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)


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

MODEL_DOSYASI = (
    PROJE_DIZINI
    / "models"
    / "gelistirilmis_fiyat_modeli.joblib"
)

RAPOR_DIZINI = PROJE_DIZINI / "reports"
GRAFIK_DIZINI = RAPOR_DIZINI / "figures"

RAPOR_DIZINI.mkdir(parents=True, exist_ok=True)
GRAFIK_DIZINI.mkdir(parents=True, exist_ok=True)


# ============================================================
# 2. VERİ VE MODELİ YÜKLEME
# ============================================================

print("=" * 65)
print("ARAÇ FİYAT TAHMİN MODELİ - HATA ANALİZİ")
print("=" * 65)

if not VERI_DOSYASI.exists():
    raise FileNotFoundError("Veri seti bulunamadı.")

if not MODEL_DOSYASI.exists():
    raise FileNotFoundError("Geliştirilmiş model bulunamadı.")

df = pd.read_csv(VERI_DOSYASI)

model = joblib.load(MODEL_DOSYASI)

print("\nVeri seti boyutu:", df.shape)
print("Model başarıyla yüklendi.")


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

X = df[ozellikler].copy()

y = pd.to_numeric(
    df["price"],
    errors="coerce"
)

gecerli = y.notna() & (y > 0)

X = X.loc[gecerli].copy()
y = y.loc[gecerli].copy()

df = df.loc[gecerli].copy()


# ============================================================
# 4. EĞİTİM VE TEST VERİSİNİ AYIRMA
# ============================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

# Test verilerinin orijinal indekslerini koruyoruz.
test_bilgileri = df.loc[X_test.index].copy()

print("\nTest kayıt sayısı:", len(X_test))


# ============================================================
# 5. TAHMİN YAPMA
# ============================================================

tahminler = model.predict(X_test)

sonuclar = test_bilgileri[
    [
        "brand",
        "model",
        "model_year",
        "milage",
        "price"
    ]
].copy()

sonuclar = sonuclar.rename(
    columns={
        "price": "Gercek_Fiyat"
    }
)

sonuclar["Tahmin_Edilen_Fiyat"] = tahminler

sonuclar["Mutlak_Hata"] = np.abs(
    sonuclar["Gercek_Fiyat"]
    - sonuclar["Tahmin_Edilen_Fiyat"]
)

sonuclar["Hata"] = (
    sonuclar["Gercek_Fiyat"]
    - sonuclar["Tahmin_Edilen_Fiyat"]
)

sonuclar["Yuzdesel_Hata"] = (
    sonuclar["Mutlak_Hata"]
    / sonuclar["Gercek_Fiyat"]
) * 100


# ============================================================
# 6. GENEL MODEL PERFORMANSI
# ============================================================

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
    sonuclar["Yuzdesel_Hata"]
)

print("\n" + "=" * 65)
print("GENEL MODEL PERFORMANSI")
print("=" * 65)

print(f"MAE:  {mae:,.2f} $")
print(f"RMSE: {rmse:,.2f} $")
print(f"R²:   {r2:.4f}")
print(f"MAPE: %{mape:.2f}")


# ============================================================
# 7. EN YÜKSEK HATALI ARAÇLAR
# ============================================================

print("\n" + "=" * 65)
print("EN YÜKSEK HATA YAPILAN 10 ARAÇ")
print("=" * 65)

en_yuksek_hatalar = sonuclar.sort_values(
    by="Mutlak_Hata",
    ascending=False
).head(10)

print(
    en_yuksek_hatalar.to_string(
        index=False,
        formatters={
            "Gercek_Fiyat": lambda x: f"{x:,.2f}",
            "Tahmin_Edilen_Fiyat": lambda x: f"{x:,.2f}",
            "Mutlak_Hata": lambda x: f"{x:,.2f}",
            "Hata": lambda x: f"{x:,.2f}",
            "Yuzdesel_Hata": lambda x: f"%{x:.2f}"
        }
    )
)


# ============================================================
# 8. EN DÜŞÜK HATALI ARAÇLAR
# ============================================================

print("\n" + "=" * 65)
print("EN DÜŞÜK HATA YAPILAN 10 ARAÇ")
print("=" * 65)

en_dusuk_hatalar = sonuclar.sort_values(
    by="Mutlak_Hata",
    ascending=True
).head(10)

print(
    en_dusuk_hatalar.to_string(
        index=False,
        formatters={
            "Gercek_Fiyat": lambda x: f"{x:,.2f}",
            "Tahmin_Edilen_Fiyat": lambda x: f"{x:,.2f}",
            "Mutlak_Hata": lambda x: f"{x:,.2f}"
        }
    )
)


# ============================================================
# 9. FİYAT GRUPLARINA GÖRE HATA ANALİZİ
# ============================================================

sonuclar["Fiyat_Grubu"] = pd.cut(
    sonuclar["Gercek_Fiyat"],
    bins=[
        0,
        20000,
        50000,
        100000,
        np.inf
    ],
    labels=[
        "0-20.000 $",
        "20.000-50.000 $",
        "50.000-100.000 $",
        "100.000 $ üzeri"
    ]
)

grup_analizi = sonuclar.groupby(
    "Fiyat_Grubu",
    observed=False
).agg(
    Arac_Sayisi=("Gercek_Fiyat", "count"),
    Ortalama_MAE=("Mutlak_Hata", "mean"),
    Ortalama_Yuzdesel_Hata=("Yuzdesel_Hata", "mean")
).reset_index()

print("\n" + "=" * 65)
print("FİYAT GRUPLARINA GÖRE HATA ANALİZİ")
print("=" * 65)

print(grup_analizi.to_string(index=False))


# ============================================================
# 10. RAPORLARI KAYDETME
# ============================================================

tahmin_raporu = (
    RAPOR_DIZINI
    / "hata_analizi_tum_sonuclar.csv"
)

en_yuksek_rapor = (
    RAPOR_DIZINI
    / "hata_analizi_en_yuksek_10.csv"
)

grup_raporu = (
    RAPOR_DIZINI
    / "hata_analizi_fiyat_gruplari.csv"
)

sonuclar.to_csv(
    tahmin_raporu,
    index=False
)

en_yuksek_hatalar.to_csv(
    en_yuksek_rapor,
    index=False
)

grup_analizi.to_csv(
    grup_raporu,
    index=False
)


# ============================================================
# 11. GRAFİK 1 - HATA DAĞILIMI
# ============================================================

plt.figure(figsize=(10, 6))

plt.hist(
    sonuclar["Hata"],
    bins=40,
    edgecolor="black"
)

plt.axvline(
    0,
    linestyle="--",
    label="Sıfır hata"
)

plt.title("Model Tahmin Hatalarının Dağılımı")
plt.xlabel("Gerçek Fiyat - Tahmin Edilen Fiyat ($)")
plt.ylabel("Araç Sayısı")
plt.legend()
plt.tight_layout()

plt.savefig(
    GRAFIK_DIZINI / "05_hata_dagilimi.png",
    dpi=300
)

plt.close()


# ============================================================
# 12. GRAFİK 2 - GERÇEK VE TAHMİN EDİLEN FİYATLAR
# ============================================================

plt.figure(figsize=(10, 6))

plt.scatter(
    sonuclar["Gercek_Fiyat"],
    sonuclar["Tahmin_Edilen_Fiyat"],
    alpha=0.5
)

alt = min(
    sonuclar["Gercek_Fiyat"].min(),
    sonuclar["Tahmin_Edilen_Fiyat"].min()
)

ust = max(
    sonuclar["Gercek_Fiyat"].max(),
    sonuclar["Tahmin_Edilen_Fiyat"].max()
)

plt.plot(
    [alt, ust],
    [alt, ust],
    linestyle="--",
    label="İdeal tahmin"
)

plt.title("Gerçek Fiyat ve Tahmin Edilen Fiyat")
plt.xlabel("Gerçek Fiyat ($)")
plt.ylabel("Tahmin Edilen Fiyat ($)")
plt.legend()
plt.tight_layout()

plt.savefig(
    GRAFIK_DIZINI / "06_gercek_tahmin_karsilastirma.png",
    dpi=300
)

plt.close()


# ============================================================
# 13. GRAFİK 3 - FİYAT GRUPLARINA GÖRE MAE
# ============================================================

plt.figure(figsize=(10, 6))

plt.bar(
    grup_analizi["Fiyat_Grubu"].astype(str),
    grup_analizi["Ortalama_MAE"]
)

plt.title("Fiyat Gruplarına Göre Ortalama Tahmin Hatası")
plt.xlabel("Gerçek Fiyat Grubu")
plt.ylabel("Ortalama Mutlak Hata ($)")
plt.xticks(rotation=15)
plt.tight_layout()

plt.savefig(
    GRAFIK_DIZINI / "07_fiyat_gruplarina_gore_hata.png",
    dpi=300
)

plt.close()


# ============================================================
# 14. TAMAMLANDI
# ============================================================

print("\n" + "=" * 65)
print("HATA ANALİZİ TAMAMLANDI")
print("=" * 65)

print("\nOluşturulan raporlar:")
print(tahmin_raporu)
print(en_yuksek_rapor)
print(grup_raporu)

print("\nOluşturulan grafikler:")
print("05_hata_dagilimi.png")
print("06_gercek_tahmin_karsilastirma.png")
print("07_fiyat_gruplarina_gore_hata.png")