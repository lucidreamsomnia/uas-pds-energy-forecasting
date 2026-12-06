# ============================================================
# UAS PEMODELAN DAN SIMULASI
# PERAMALAN KONSUMSI ENERGI RUMAH TANGGA
# METODE SIMPLE EXPONENTIAL SMOOTHING (SES)
# ============================================================


# ============================================================
# 1. IMPORT LIBRARY
# ============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from scipy.optimize import minimize_scalar
from pathlib import Path


# ============================================================
# 2. KONFIGURASI DIREKTORI
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

DATA_PATH = BASE_DIR / "appliances_energy_daily_136days.csv"
OUTPUT_DIR = BASE_DIR / "outputs"

# Membuat folder output jika belum tersedia
OUTPUT_DIR.mkdir(exist_ok=True)


# ============================================================
# 3. MEMBACA DAN MEMERIKSA DATASET
# ============================================================

print("=" * 65)
print("PERAMALAN KONSUMSI ENERGI RUMAH TANGGA")
print("METODE SIMPLE EXPONENTIAL SMOOTHING")
print("=" * 65)

# Membaca dataset
df = pd.read_csv(DATA_PATH)

# Memastikan kolom yang dibutuhkan tersedia
required_columns = ["Date", "Total_Energy_Wh", "Split"]

if not all(column in df.columns for column in required_columns):
    raise ValueError("Kolom dataset tidak sesuai dengan kebutuhan program.")

# Mengubah kolom tanggal menjadi datetime
df["Date"] = pd.to_datetime(df["Date"])

# Memastikan dataset tidak memiliki nilai kosong
if df[required_columns].isnull().any().any():
    raise ValueError("Dataset memiliki nilai kosong.")

# Mengurutkan data berdasarkan tanggal
df = df.sort_values("Date").reset_index(drop=True)

print("\nINFORMASI DATASET")
print("-" * 65)
print(f"Jumlah observasi : {len(df)}")
print(f"Periode data     : {df['Date'].min().date()} "
      f"sampai {df['Date'].max().date()}")


# ============================================================
# 4. MEMISAHKAN DATA TRAINING DAN TESTING
# ============================================================

train_df = df[df["Split"] == "Training"].copy()
test_df = df[df["Split"] == "Testing"].copy()

# Mengambil nilai konsumsi energi
train = train_df["Total_Energy_Wh"].to_numpy(dtype=float)
test = test_df["Total_Energy_Wh"].to_numpy(dtype=float)

if len(train) < 2 or len(test) == 0:
    raise ValueError("Jumlah data training atau testing tidak mencukupi.")

print("\nPEMBAGIAN DATA")
print("-" * 65)
print(f"Data Training : {len(train)} observasi")
print(f"Data Testing  : {len(test)} observasi")


# ============================================================
# 4A. ANALISIS KARAKTERISTIK DATA
# ============================================================

def analyze_data(series, name):
    """
    Menghitung statistik deskriptif dan
    koefisien variasi suatu kelompok data.
    """

    statistics = {
        "Jumlah Data": len(series),
        "Rata-rata": np.mean(series),
        "Median": np.median(series),
        "Standar Deviasi": np.std(series, ddof=1),
        "Minimum": np.min(series),
        "Maksimum": np.max(series),
        "Koefisien Variasi (%)": (
            np.std(series, ddof=1) / np.mean(series)
        ) * 100
    }

    return pd.Series(statistics, name=name)


# Menghitung statistik training, testing, dan keseluruhan
training_stats = analyze_data(train, "Training")
testing_stats = analyze_data(test, "Testing")
overall_stats = analyze_data(
    df["Total_Energy_Wh"].to_numpy(dtype=float),
    "Keseluruhan"
)

# Menggabungkan hasil statistik
descriptive_stats = pd.concat(
    [training_stats, testing_stats, overall_stats],
    axis=1
)

print("\nANALISIS KARAKTERISTIK DATA")
print("-" * 65)
print(descriptive_stats.round(2).to_string())

# Menyimpan statistik deskriptif
descriptive_stats.to_csv(
    OUTPUT_DIR / "data_characteristics.csv"
)

print("\nStatistik karakteristik data berhasil disimpan.")


# ==========================================================
# ANALISIS LANJUTAN KARAKTERISTIK DATA TIME SERIES
# ==========================================================

from scipy.stats import linregress, kruskal

print("\nANALISIS LANJUTAN KARAKTERISTIK DATA")
print("-" * 65)

# Membaca data harian
df_daily = pd.read_csv("appliances_energy_daily_136days.csv")
df_daily["Date"] = pd.to_datetime(df_daily["Date"])

# Mengambil nilai konsumsi energi
series = df_daily["Total_Energy_Wh"].astype(float)

# ----------------------------------------------------------
# 1. ANALISIS TREN LINEAR
# ----------------------------------------------------------

x = np.arange(len(series))
trend_result = linregress(x, series)

print("\n1. ANALISIS TREN")
print("-" * 65)
print(f"Slope             : {trend_result.slope:.2f} Wh/hari")
print(f"Korelasi (r)      : {trend_result.rvalue:.4f}")
print(f"P-value           : {trend_result.pvalue:.4f}")

if trend_result.pvalue < 0.05:
    if trend_result.slope > 0:
        print("Kesimpulan        : Terdapat tren meningkat secara linear.")
    elif trend_result.slope < 0:
        print("Kesimpulan        : Terdapat tren menurun secara linear.")
else:
    print("Kesimpulan        : Tidak ditemukan tren linear yang signifikan.")

# ----------------------------------------------------------
# 2. ANALISIS POLA KONSUMSI BERDASARKAN HARI
# ----------------------------------------------------------

df_daily["Day"] = df_daily["Date"].dt.day_name()

day_order = [
    "Monday", "Tuesday", "Wednesday",
    "Thursday", "Friday", "Saturday", "Sunday"
]

day_profile = (
    df_daily.groupby("Day")["Total_Energy_Wh"]
    .agg(["mean", "median", "std", "count"])
    .reindex(day_order)
)

print("\n2. RATA-RATA KONSUMSI BERDASARKAN HARI")
print("-" * 65)
print(day_profile.round(2))

# Pengujian perbedaan konsumsi antarhari
groups = [
    df_daily.loc[df_daily["Day"] == day, "Total_Energy_Wh"].values
    for day in day_order
]

stat, p_value = kruskal(*groups)

print(f"\nStatistik Kruskal-Wallis : {stat:.4f}")
print(f"P-value                 : {p_value:.4f}")

if p_value < 0.05:
    print("Kesimpulan: Terdapat perbedaan distribusi konsumsi antarhari.")
else:
    print("Kesimpulan: Tidak ditemukan perbedaan distribusi yang signifikan.")

# ----------------------------------------------------------
# 3. ANALISIS AUTOKORELASI
# ----------------------------------------------------------

print("\n3. ANALISIS AUTOKORELASI")
print("-" * 65)

for lag in [1, 7, 14]:
    correlation = series.autocorr(lag=lag)
    print(f"Autokorelasi lag {lag:2d}: {correlation:.4f}")

# ----------------------------------------------------------
# 4. DETEKSI OUTLIER DENGAN METODE IQR
# ----------------------------------------------------------

q1 = series.quantile(0.25)
q3 = series.quantile(0.75)
iqr = q3 - q1

lower_bound = q1 - 1.5 * iqr
upper_bound = q3 + 1.5 * iqr

outliers = df_daily[
    (df_daily["Total_Energy_Wh"] < lower_bound) |
    (df_daily["Total_Energy_Wh"] > upper_bound)
]

print("\n4. DETEKSI OUTLIER (METODE IQR)")
print("-" * 65)
print(f"Batas bawah       : {lower_bound:.2f} Wh")
print(f"Batas atas        : {upper_bound:.2f} Wh")
print(f"Jumlah outlier    : {len(outliers)}")
print(f"Persentase        : {len(outliers) / len(series) * 100:.2f}%")

if len(outliers) > 0:
    print("\nTanggal dan nilai yang terdeteksi:")
    print(outliers[["Date", "Total_Energy_Wh"]].to_string(index=False))
else:
    print("Tidak ditemukan outlier berdasarkan batas IQR.")

# ----------------------------------------------------------
# 5. MENYIMPAN HASIL ANALISIS
# ----------------------------------------------------------

day_profile.to_csv("outputs/weekly_consumption_profile.csv")

print("\nHasil profil konsumsi mingguan disimpan.")
print("Analisis karakteristik data selesai.")


# ============================================================
# 5. IMPLEMENTASI SIMPLE EXPONENTIAL SMOOTHING
# ============================================================

def ses_fit(series, alpha):
    """
    Menghitung fitted forecast dan level akhir
    menggunakan Simple Exponential Smoothing.
    """

    level = series[0]
    forecasts = []

    for actual in series[1:]:

        # Prediksi untuk periode berikutnya
        forecasts.append(level)

        # Memperbarui nilai level
        level = alpha * actual + (1 - alpha) * level

    return np.array(forecasts), level


# ============================================================
# 6. OPTIMASI NILAI ALPHA
# ============================================================

def objective(alpha):
    """
    Fungsi objektif untuk meminimalkan
    Sum of Squared Errors (SSE) pada data training.
    """

    predictions, _ = ses_fit(train, alpha)

    errors = train[1:] - predictions

    sse = np.sum(errors ** 2)

    return sse


# Mencari nilai alpha optimal
optimization_result = minimize_scalar(
    objective,
    bounds=(0.000001, 0.999999),
    method="bounded"
)

if not optimization_result.success:
    raise RuntimeError("Optimasi alpha tidak berhasil.")

best_alpha = optimization_result.x

# Menghitung fitted forecast dan level akhir training
train_predictions, final_level = ses_fit(
    train,
    best_alpha
)

print("\nHASIL OPTIMASI SES")
print("-" * 65)
print(f"Alpha Optimal : {best_alpha:.8f}")
print(f"SSE Training  : {optimization_result.fun:.2f}")
print(f"Level Akhir   : {final_level:.2f} Wh/hari")


# ============================================================
# 7. MELAKUKAN FORECASTING PADA DATA TESTING
# ============================================================

# Multi-step forecasting:
# Prediksi seluruh periode testing menggunakan
# level akhir dari data training.

ses_predictions = np.full(
    len(test),
    final_level
)

# Membuat DataFrame hasil prediksi SES
ses_results = pd.DataFrame({
    "Date": test_df["Date"].to_numpy(),
    "Actual": test,
    "SES_Forecast": ses_predictions
})


# ============================================================
# 8. EVALUASI MODEL SES
# ============================================================

def calculate_metrics(actual, predicted):
    """
    Menghitung MAE, RMSE, dan MAPE.
    """

    errors = actual - predicted

    mae = np.mean(np.abs(errors))

    rmse = np.sqrt(np.mean(errors ** 2))

    mape = np.mean(
        np.abs(errors / actual)
    ) * 100

    return mae, rmse, mape


ses_mae, ses_rmse, ses_mape = calculate_metrics(
    test,
    ses_predictions
)

print("\nEVALUASI SIMPLE EXPONENTIAL SMOOTHING")
print("-" * 65)
print(f"MAE  : {ses_mae:.2f} Wh/hari")
print(f"RMSE : {ses_rmse:.2f} Wh/hari")
print(f"MAPE : {ses_mape:.2f}%")


# ============================================================
# 9. PERBANDINGAN DENGAN NAIVE FORECASTING
# ============================================================

# Naive Forecasting menggunakan nilai aktual
# terakhir dari data training sebagai prediksi.

naive_value = train[-1]

naive_predictions = np.full(
    len(test),
    naive_value
)

# Menghitung evaluasi Naive Forecasting
naive_mae, naive_rmse, naive_mape = calculate_metrics(
    test,
    naive_predictions
)

print("\nEVALUASI NAIVE FORECASTING")
print("-" * 65)
print(f"Nilai Prediksi : {naive_value:.2f} Wh/hari")
print(f"MAE            : {naive_mae:.2f} Wh/hari")
print(f"RMSE           : {naive_rmse:.2f} Wh/hari")
print(f"MAPE           : {naive_mape:.2f}%")


# ============================================================
# 10. TABEL PERBANDINGAN MODEL
# ============================================================

comparison = pd.DataFrame({
    "Metode": [
        "Simple Exponential Smoothing",
        "Naive Forecasting"
    ],
    "MAE": [
        ses_mae,
        naive_mae
    ],
    "RMSE": [
        ses_rmse,
        naive_rmse
    ],
    "MAPE": [
        ses_mape,
        naive_mape
    ]
})

print("\nPERBANDINGAN HASIL MODEL")
print("-" * 65)
print(comparison.round(2).to_string(index=False))


# ============================================================
# 11. MENYIMPAN HASIL PREDIKSI
# ============================================================

# Menambahkan hasil prediksi Naive
ses_results["Naive_Forecast"] = naive_predictions

# Menyimpan hasil prediksi
ses_results.to_csv(
    OUTPUT_DIR / "prediction_results.csv",
    index=False
)

# Menyimpan tabel evaluasi
comparison.to_csv(
    OUTPUT_DIR / "model_comparison.csv",
    index=False
)


# ============================================================
# 12. VISUALISASI AKTUAL VS PREDIKSI SES
# ============================================================

plt.figure(figsize=(12, 6))

plt.plot(
    test_df["Date"],
    test,
    marker="o",
    linewidth=1.5,
    label="Aktual"
)

plt.plot(
    test_df["Date"],
    ses_predictions,
    linestyle="--",
    linewidth=2,
    label="Prediksi SES"
)

plt.title(
    "Perbandingan Konsumsi Energi Aktual dan Prediksi SES"
)

plt.xlabel("Tanggal")
plt.ylabel("Konsumsi Energi (Wh/hari)")

plt.xticks(rotation=45)
plt.grid(True, alpha=0.3)
plt.legend()
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "grafik_aktual_vs_prediksi_ses.png",
    dpi=180,
    bbox_inches="tight"
)

plt.close()


# ============================================================
# 13. VISUALISASI SES VS NAIVE FORECASTING
# ============================================================

plt.figure(figsize=(12, 6))

plt.plot(
    test_df["Date"],
    test,
    marker="o",
    linewidth=1.5,
    label="Aktual"
)

plt.plot(
    test_df["Date"],
    ses_predictions,
    linestyle="--",
    linewidth=2,
    label="Simple Exponential Smoothing"
)

plt.plot(
    test_df["Date"],
    naive_predictions,
    linestyle=":",
    linewidth=2,
    label="Naive Forecasting"
)

plt.title(
    "Perbandingan Aktual, SES, dan Naive Forecasting"
)

plt.xlabel("Tanggal")
plt.ylabel("Konsumsi Energi (Wh/hari)")

plt.xticks(rotation=45)
plt.grid(True, alpha=0.3)
plt.legend()
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "perbandingan_ses_naive.png",
    dpi=180,
    bbox_inches="tight"
)

plt.close()


# ============================================================
# 14. RINGKASAN AKHIR PROGRAM
# ============================================================

print("\n" + "=" * 65)
print("PROGRAM SELESAI")
print("=" * 65)

print(f"Alpha Optimal       : {best_alpha:.8f}")
print(f"MAE SES             : {ses_mae:.2f}")
print(f"RMSE SES            : {ses_rmse:.2f}")
print(f"MAPE SES            : {ses_mape:.2f}%")

print("\nFile hasil tersimpan di folder outputs:")
print("- prediction_results.csv")
print("- model_comparison.csv")
print("- grafik_aktual_vs_prediksi_ses.png")
print("- perbandingan_ses_naive.png")

print("\nSeluruh proses berhasil diselesaikan.")