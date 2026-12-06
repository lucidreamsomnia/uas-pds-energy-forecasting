# ============================================================
# UAS PEMODELAN DAN SIMULASI
# PERAMALAN KONSUMSI ENERGI PERALATAN RUMAH TANGGA
# SES dengan pembanding Naive dan Mean Forecasting
# ============================================================

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import minimize_scalar
from scipy.stats import linregress, kruskal

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "appliances_energy_daily_136days.csv"
OUTPUT_DIR = BASE_DIR / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)


def calculate_metrics(actual, predicted):
    """Menghitung MAE, RMSE, dan MAPE."""
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    if np.any(actual == 0):
        raise ValueError("MAPE tidak dapat dihitung jika terdapat nilai aktual nol.")
    errors = actual - predicted
    return {
        "MAE": np.mean(np.abs(errors)),
        "RMSE": np.sqrt(np.mean(errors ** 2)),
        "MAPE": np.mean(np.abs(errors / actual)) * 100,
    }


def ses_fit(values, alpha):
    """Menghasilkan ramalan satu-langkah training dan level terakhir."""
    level = float(values[0])
    forecasts = []
    for actual in values[1:]:
        forecasts.append(level)
        level = alpha * actual + (1 - alpha) * level
    return np.asarray(forecasts), level


def analyze_data(values, name):
    values = np.asarray(values, dtype=float)
    std = np.std(values, ddof=1)
    mean = np.mean(values)
    return pd.Series({
        "Jumlah Data": len(values),
        "Rata-rata": mean,
        "Median": np.median(values),
        "Standar Deviasi": std,
        "Minimum": np.min(values),
        "Maksimum": np.max(values),
        "Koefisien Variasi (%)": std / mean * 100 if mean else np.nan,
    }, name=name)


def main():
    print("=" * 68)
    print("PERAMALAN KONSUMSI ENERGI PERALATAN RUMAH TANGGA")
    print("SIMPLE EXPONENTIAL SMOOTHING DAN METODE PEMBANDING")
    print("=" * 68)

    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset harian tidak ditemukan: {DATA_PATH}")

    df = pd.read_csv(DATA_PATH)
    required = ["Date", "Total_Energy_Wh", "Split"]
    if not set(required).issubset(df.columns):
        raise ValueError(f"Dataset harus memiliki kolom: {required}")
    if df[required].isnull().any().any():
        raise ValueError("Dataset memiliki nilai kosong pada kolom yang dibutuhkan.")

    df["Date"] = pd.to_datetime(df["Date"], errors="raise")
    df["Total_Energy_Wh"] = pd.to_numeric(df["Total_Energy_Wh"], errors="raise")
    df = df.sort_values("Date").reset_index(drop=True)
    if df["Date"].duplicated().any():
        raise ValueError("Dataset memiliki tanggal duplikat.")
    if not set(df["Split"].unique()).issubset({"Training", "Testing"}):
        raise ValueError("Label Split hanya boleh Training atau Testing.")

    train_df = df[df["Split"] == "Training"].copy()
    test_df = df[df["Split"] == "Testing"].copy()
    train = train_df["Total_Energy_Wh"].to_numpy(dtype=float)
    test = test_df["Total_Energy_Wh"].to_numpy(dtype=float)
    if len(train) < 2 or len(test) == 0:
        raise ValueError("Data training/testing tidak mencukupi.")

    print(f"\nJumlah observasi : {len(df)}")
    print(f"Periode          : {df['Date'].min():%d-%m-%Y} s.d. {df['Date'].max():%d-%m-%Y}")
    print(f"Training/testing: {len(train)} / {len(test)}")

    # 1. Statistik deskriptif
    stats = pd.concat([
        analyze_data(train, "Training"),
        analyze_data(test, "Testing"),
        analyze_data(df["Total_Energy_Wh"], "Keseluruhan"),
    ], axis=1)
    stats.to_csv(OUTPUT_DIR / "data_characteristics.csv")
    print("\nKARAKTERISTIK DATA")
    print(stats.round(2).to_string())

    # 2. Analisis eksploratif keseluruhan data (tidak digunakan untuk fitting)
    series = df["Total_Energy_Wh"].astype(float)
    trend = linregress(np.arange(len(series)), series)
    df["Day"] = df["Date"].dt.day_name()
    day_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    day_profile = (df.groupby("Day")["Total_Energy_Wh"]
                   .agg(["mean", "median", "std", "count"]).reindex(day_order))
    day_profile.to_csv(OUTPUT_DIR / "weekly_consumption_profile.csv")
    groups = [df.loc[df["Day"] == day, "Total_Energy_Wh"].to_numpy() for day in day_order]
    kw_stat, kw_p = kruskal(*groups)
    acf = {lag: series.autocorr(lag=lag) for lag in [1, 7, 14]}
    q1, q3 = series.quantile([0.25, 0.75])
    iqr = q3 - q1
    lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    outliers = df[(series < lower) | (series > upper)][["Date", "Total_Energy_Wh"]].copy()
    outliers.to_csv(OUTPUT_DIR / "iqr_outliers.csv", index=False)

    print("\nANALISIS EKSPLORATIF (SELURUH DATA; BUKAN UNTUK OPTIMASI MODEL)")
    print(f"Tren linear: slope={trend.slope:.2f}, r={trend.rvalue:.4f}, p={trend.pvalue:.4f}")
    print(f"Kruskal-Wallis: statistik={kw_stat:.4f}, p={kw_p:.4f}")
    print("Autokorelasi:", ", ".join(f"lag {k}={v:.4f}" for k, v in acf.items()))
    print(f"Kandidat outlier IQR: {len(outliers)} ({len(outliers)/len(df)*100:.2f}%)")

    # 3. Optimasi alpha hanya menggunakan training
    def objective(alpha):
        fitted, _ = ses_fit(train, alpha)
        return np.sum((train[1:] - fitted) ** 2)

    opt = minimize_scalar(objective, bounds=(0.000001, 0.999999), method="bounded")
    if not opt.success:
        raise RuntimeError("Optimasi alpha tidak berhasil.")
    alpha = float(opt.x)
    _, final_level = ses_fit(train, alpha)
    print("\nHASIL OPTIMASI SES")
    print(f"Alpha optimal : {alpha:.8f}")
    print(f"SSE training  : {opt.fun:.2f}")
    print(f"Level akhir   : {final_level:.2f} Wh/hari")

    # 4. Tiga metode pada horizon testing yang sama
    ses_pred = np.full(len(test), final_level)
    naive_value = float(train[-1])
    naive_pred = np.full(len(test), naive_value)
    mean_value = float(np.mean(train))
    mean_pred = np.full(len(test), mean_value)

    predictions = pd.DataFrame({
        "Date": test_df["Date"].to_numpy(),
        "Actual": test,
        "SES_Forecast": ses_pred,
        "Naive_Forecast": naive_pred,
        "Mean_Forecast": mean_pred,
    })
    predictions.to_csv(OUTPUT_DIR / "prediction_results.csv", index=False)

    rows = []
    for name, pred in [
        ("Simple Exponential Smoothing", ses_pred),
        ("Naive Forecasting", naive_pred),
        ("Mean Forecasting", mean_pred),
    ]:
        rows.append({"Metode": name, **calculate_metrics(test, pred)})
    comparison = pd.DataFrame(rows)
    comparison.to_csv(OUTPUT_DIR / "model_comparison.csv", index=False)
    print("\nPERBANDINGAN MODEL PADA DATA TESTING")
    print(comparison.round(2).to_string(index=False))

    # 5. Analisis kontribusi error SES
    error_analysis = predictions[["Date", "Actual", "SES_Forecast"]].copy()
    error_analysis["Absolute_Error"] = np.abs(error_analysis["Actual"] - error_analysis["SES_Forecast"])
    total_abs_error = error_analysis["Absolute_Error"].sum()
    error_analysis["Error_Contribution_%"] = (
        error_analysis["Absolute_Error"] / total_abs_error * 100 if total_abs_error else 0
    )
    error_analysis = error_analysis.sort_values("Absolute_Error", ascending=False)
    error_analysis.to_csv(OUTPUT_DIR / "ses_error_analysis.csv", index=False)
    top4_share = error_analysis.head(4)["Absolute_Error"].sum() / total_abs_error * 100
    print(f"\nKontribusi 4 error absolut terbesar SES: {top4_share:.2f}% dari total error absolut.")
    print(error_analysis.head(4).to_string(index=False))

    # 6. Grafik historis penuh dengan pemisahan training/testing
    plt.figure(figsize=(13, 5.5))
    plt.plot(df["Date"], df["Total_Energy_Wh"], linewidth=1.2, marker="o", markersize=2.5, label="Konsumsi aktual")
    split_date = test_df["Date"].min()
    plt.axvline(split_date, color="red", linestyle="--", linewidth=1.5, label="Awal periode testing")
    plt.title("Riwayat Konsumsi Energi Harian")
    plt.xlabel("Tanggal")
    plt.ylabel("Konsumsi energi (Wh/hari)")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.xticks(rotation=35)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "grafik_historis_konsumsi.png", dpi=180, bbox_inches="tight")
    plt.close()

    # 7. Grafik peramalan tiga metode
    plt.figure(figsize=(13, 5.5))
    plt.plot(test_df["Date"], test, marker="o", linewidth=1.5, label="Aktual")
    plt.plot(test_df["Date"], ses_pred, linestyle="--", linewidth=2, label="SES")
    plt.plot(test_df["Date"], naive_pred, linestyle=":", linewidth=2, label="Naive")
    plt.plot(test_df["Date"], mean_pred, linestyle="-.", linewidth=2, label="Mean")
    plt.title("Perbandingan Aktual dan Hasil Peramalan pada Periode Testing")
    plt.xlabel("Tanggal")
    plt.ylabel("Konsumsi energi (Wh/hari)")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.xticks(rotation=35)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "perbandingan_tiga_metode.png", dpi=180, bbox_inches="tight")
    plt.close()

    # Kompatibilitas: tetap hasilkan nama grafik lama yang digunakan dokumen sebelumnya
    plt.figure(figsize=(13, 5.5))
    plt.plot(test_df["Date"], test, marker="o", linewidth=1.5, label="Aktual")
    plt.plot(test_df["Date"], ses_pred, linestyle="--", linewidth=2, label="Prediksi SES")
    plt.title("Perbandingan Konsumsi Energi Aktual dan Prediksi SES")
    plt.xlabel("Tanggal")
    plt.ylabel("Konsumsi energi (Wh/hari)")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.xticks(rotation=35)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "grafik_aktual_vs_prediksi_ses.png", dpi=180, bbox_inches="tight")
    plt.close()

    # Grafik nama lama dipertahankan, kini berisi tiga metode
    import shutil
    shutil.copy2(OUTPUT_DIR / "perbandingan_tiga_metode.png", OUTPUT_DIR / "perbandingan_ses_naive.png")

    print("\nPROGRAM SELESAI")
    print("Output tersimpan di:", OUTPUT_DIR)
    for filename in [
        "prediction_results.csv", "model_comparison.csv", "data_characteristics.csv",
        "weekly_consumption_profile.csv", "iqr_outliers.csv", "ses_error_analysis.csv",
        "grafik_historis_konsumsi.png", "grafik_aktual_vs_prediksi_ses.png",
        "perbandingan_tiga_metode.png", "perbandingan_ses_naive.png",
    ]:
        print("-", filename)


if __name__ == "__main__":
    main()
