import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path


# ============================================================
# 1. DOSYA YOLLARI
# ============================================================

PROJE_DIZINI = Path(__file__).resolve().parent

VERI_DOSYASI = (
    PROJE_DIZINI
    / "data"
    / "processed"
    / "used_cars_clean.csv"
)

RAPOR_DIZINI = PROJE_DIZINI / "reports"
GRAFIK_DIZINI = RAPOR_DIZINI / "figures"

RAPOR_DIZINI.mkdir(parents=True, exist_ok=True)
GRAFIK_DIZINI.mkdir(parents=True, exist_ok=True)


# ============================================================
# 2. VERİ SETİNİ OKUMA
# ============================================================

print("=" * 65)
print("AYKIRI DEĞER ANALİZİ")
print("=" * 65)

df = pd.read_csv(VERI_DOSYASI)

print("\nVeri seti boyutu:", df.shape)


# ============================================================
# 3. FİYAT İSTATİSTİKLERİ
# ============================================================

print("\nFİYAT İSTATİSTİKLERİ")
print("-" * 65)

print(
    df["price"].describe(
        percentiles=[
            0.25,
            0.50,
            0.75,
            0.90,
            0.95,
            0.99,
            0.995
        ]
    )
)


# ============================================================
# 4. IQR YÖNTEMİ İLE AYKIRI DEĞER TESPİTİ
# ============================================================

Q1 = df["price"].quantile(0.25)
Q3 = df["price"].quantile(0.75)

IQR = Q3 - Q1

alt_sinir = Q1 - 1.5 * IQR
ust_sinir = Q3 + 1.5 * IQR

aykiri_degerler = df[
    (df["price"] < alt_sinir)
    | (df["price"] > ust_sinir)
].copy()

print("\nIQR ANALİZİ")
print("-" * 65)

print(f"Q1: {Q1:,.2f} $")
print(f"Q3: {Q3:,.2f} $")
print(f"IQR: {IQR:,.2f} $")
print(f"Alt sınır: {alt_sinir:,.2f} $")
print(f"Üst sınır: {ust_sinir:,.2f} $")

print("\nAykırı değer sayısı:", len(aykiri_degerler))

print(
    "Aykırı değer oranı: "
    f"%{len(aykiri_degerler) / len(df) * 100:.2f}"
)


# ============================================================
# 5. EN YÜKSEK FİYATLI AYKIRI ARAÇLAR
# ============================================================

print("\nEN YÜKSEK FİYATLI 20 AYKIRI ARAÇ")
print("-" * 65)

sutunlar = [
    "brand",
    "model",
    "model_year",
    "milage",
    "price"
]

print(
    aykiri_degerler
    .nlargest(20, "price")[sutunlar]
    .to_string(index=False)
)


# ============================================================
# 6. FİYAT DAĞILIMI GRAFİĞİ
# ============================================================

plt.figure(figsize=(10, 6))

plt.hist(
    df["price"],
    bins=50,
    edgecolor="black"
)

plt.axvline(
    ust_sinir,
    linestyle="--",
    label="IQR üst sınırı"
)

plt.title("Araç Fiyatlarının Dağılımı")
plt.xlabel("Araç Fiyatı ($)")
plt.ylabel("Araç Sayısı")
plt.legend()
plt.tight_layout()

plt.savefig(
    GRAFIK_DIZINI / "08_aykiri_deger_fiyat_dagilimi.png",
    dpi=300
)

plt.close()


# ============================================================
# 7. LOGARİTMİK FİYAT DAĞILIMI
# ============================================================

plt.figure(figsize=(10, 6))

plt.hist(
    np.log1p(df["price"]),
    bins=50,
    edgecolor="black"
)

plt.title("Logaritmik Araç Fiyatı Dağılımı")
plt.xlabel("Log(1 + Araç Fiyatı)")
plt.ylabel("Araç Sayısı")
plt.tight_layout()

plt.savefig(
    GRAFIK_DIZINI / "09_logaritmik_fiyat_dagilimi.png",
    dpi=300
)

plt.close()


# ============================================================
# 8. BOX PLOT
# ============================================================

plt.figure(figsize=(10, 6))

plt.boxplot(
    df["price"],
    vert=False
)

plt.title("Araç Fiyatları Boxplot Analizi")
plt.xlabel("Araç Fiyatı ($)")
plt.tight_layout()

plt.savefig(
    GRAFIK_DIZINI / "10_aykiri_deger_boxplot.png",
    dpi=300
)

plt.close()


# ============================================================
# 9. AYKIRI DEĞERLERİ CSV OLARAK KAYDETME
# ============================================================

aykiri_dosya = (
    RAPOR_DIZINI
    / "aykiri_degerler.csv"
)

aykiri_degerler.to_csv(
    aykiri_dosya,
    index=False
)


# ============================================================
# 10. ANALİZ ÖZETİ
# ============================================================

ozet = pd.DataFrame([
    {
        "Toplam_Arac": len(df),
        "Aykiri_Arac": len(aykiri_degerler),
        "Aykiri_Orani": (
            len(aykiri_degerler) / len(df) * 100
        ),
        "IQR_Alt_Sinir": alt_sinir,
        "IQR_Ust_Sinir": ust_sinir
    }
])

ozet_dosyasi = (
    RAPOR_DIZINI
    / "aykiri_deger_ozeti.csv"
)

ozet.to_csv(
    ozet_dosyasi,
    index=False
)


# ============================================================
# 11. TAMAMLANDI
# ============================================================

print("\n" + "=" * 65)
print("AYKIRI DEĞER ANALİZİ TAMAMLANDI")
print("=" * 65)

print("\nOluşturulan dosyalar:")
print(aykiri_dosya)
print(ozet_dosyasi)

print("\nOluşturulan grafikler:")
print("08_aykiri_deger_fiyat_dagilimi.png")
print("09_logaritmik_fiyat_dagilimi.png")
print("10_aykiri_deger_boxplot.png")

print("\nNOT:")
print(
    "Aykırı değerler otomatik olarak silinmemiştir. "
    "Yalnızca istatistiksel olarak tespit edilmiştir."
)