# ============================================================
# PREPROCESSING DATASET
# Appliances Energy Prediction (UCI) -> konsumsi harian (Wh/hari)
# ============================================================
#
# Alur:
#   1. Membaca data asli (interval 10 menit) dari data/energydata_complete.csv
#   2. Menjumlahkan kolom "Appliances" per hari
#   3. Membuang hari yang datanya tidak lengkap (kurang dari 144 pencatatan)
#   4. Membagi data secara kronologis: 80% Training, 20% Testing
#   5. Menyimpan hasil ke appliances_energy_daily_136days.csv
#
# Jalankan:  python preprocess.py
# ============================================================

import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

RAW_PATH = BASE_DIR / "data" / "energydata_complete.csv"
OUTPUT_PATH = BASE_DIR / "appliances_energy_daily_136days.csv"

RECORDS_PER_DAY = 24 * 6      # 1 pencatatan tiap 10 menit = 144 per hari
TRAIN_RATIO = 0.80


def main():
    if not RAW_PATH.exists():
        raise FileNotFoundError(
            f"Dataset asli tidak ditemukan: {RAW_PATH}\n"
            "Letakkan energydata_complete.csv di folder data/."
        )

    # 1. Membaca data asli
    raw = pd.read_csv(RAW_PATH, usecols=["date", "Appliances"])
    raw["date"] = pd.to_datetime(raw["date"])

    print(f"Data asli        : {len(raw)} baris")
    print(f"Periode data asli: {raw['date'].min()} s/d {raw['date'].max()}")

    # 2. Agregasi per hari
    raw["Date"] = raw["date"].dt.normalize()
    daily = (
        raw.groupby("Date")["Appliances"]
        .agg(Total_Energy_Wh="sum", Records="count")
        .reset_index()
    )

    # 3. Membuang hari tidak lengkap
    incomplete = daily[daily["Records"] < RECORDS_PER_DAY]
    for _, row in incomplete.iterrows():
        print(f"Hari dibuang     : {row['Date'].date()} "
              f"({row['Records']} dari {RECORDS_PER_DAY} pencatatan)")

    daily = daily[daily["Records"] == RECORDS_PER_DAY].copy()
    daily = daily.sort_values("Date").reset_index(drop=True)

    # 4. Pembagian training/testing secara kronologis
    n_total = len(daily)
    n_train = round(n_total * TRAIN_RATIO)   # 136 x 0,8 = 108,8 -> 109

    daily["Split"] = "Testing"
    daily.loc[: n_train - 1, "Split"] = "Training"

    # 5. Menyimpan hasil
    result = daily[["Date", "Total_Energy_Wh", "Split"]].copy()
    result["Date"] = result["Date"].dt.strftime("%Y-%m-%d")
    result.to_csv(OUTPUT_PATH, index=False)

    print(f"\nTotal hari       : {n_total}")
    print(f"Training         : {n_train}")
    print(f"Testing          : {n_total - n_train}")
    print(f"Disimpan ke      : {OUTPUT_PATH.name}")


if __name__ == "__main__":
    main()
