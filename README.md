# uas-pds-energy-forecasting

# Peramalan Konsumsi Energi Rumah Tangga

Aplikasi peramalan konsumsi energi rumah tangga menggunakan metode **Simple Exponential Smoothing (SES)** dengan optimasi parameter alpha dan evaluasi hasil menggunakan MAE, RMSE, serta MAPE.

Proyek ini dibuat untuk memenuhi tugas Ujian Akhir Semester (UAS) mata kuliah **Pemodelan dan Simulasi**.

## 1. Deskripsi Proyek

Proyek ini bertujuan menerapkan metode peramalan deret waktu untuk memperkirakan konsumsi energi rumah tangga berdasarkan data historis.

Metode utama yang digunakan adalah Simple Exponential Smoothing (SES). Nilai parameter smoothing (alpha) dioptimalkan menggunakan pendekatan minimisasi Sum of Squared Errors (SSE) pada data training.

Hasil peramalan SES kemudian dibandingkan dengan metode Naive Forecasting sebagai model pembanding.

Aplikasi menyediakan dua cara penggunaan:
- **Program utama (CLI):** menjalankan proses analisis dan peramalan melalui terminal.
- **Antarmuka GUI:** menampilkan hasil peramalan, metrik evaluasi, perbandingan model, dan visualisasi melalui dashboard berbasis CustomTkinter.

## 2. Metode yang Digunakan

### Simple Exponential Smoothing (SES)

SES merupakan metode peramalan deret waktu yang memberikan bobot lebih besar pada pengamatan terbaru melalui parameter smoothing alpha.

Nilai alpha dioptimalkan berdasarkan data training dengan meminimalkan SSE.

### Naive Forecasting

Naive Forecasting digunakan sebagai metode pembanding dengan menggunakan nilai aktual terakhir pada data training sebagai prediksi untuk seluruh periode testing.

### Evaluasi Model

Kinerja model dievaluasi menggunakan tiga metrik:
- **MAE (Mean Absolute Error)**
- **RMSE (Root Mean Squared Error)**
- **MAPE (Mean Absolute Percentage Error)**

## 3. Dataset

Dataset yang digunakan adalah **Appliances Energy Prediction** dari UCI Machine Learning Repository.

Data awal memiliki interval pencatatan setiap 10 menit. Dalam proyek ini, variabel konsumsi energi peralatan rumah tangga (`Appliances`) diagregasikan menjadi konsumsi harian dengan satuan Wh/hari.

Pembagian data:
- Total observasi: 136 hari
- Data training: 109 observasi (80%)
- Data testing: 27 observasi (20%)
- Periode pengamatan: 12 Januari 2016 – 26 Mei 2016

File dataset yang telah diproses:
`appliances_energy_daily_136days.csv`

## 4. Struktur Proyek

```text
uas-pds-energy-forecasting/
│
├── .venv/
│
├── outputs/
│   ├── data_characteristics.csv
│   ├── grafik_aktual_vs_prediksi_ses.png
│   ├── model_comparison.csv
│   ├── perbandingan_ses_naive.png
│   ├── prediction_results.csv
│   └── weekly_consumption_profile.csv
│
├── appliances_energy_daily_136days.csv
├── main.py
├── gui.py
├── README.md
├── requirements.txt
└── .gitignore
```

## 5. Teknologi dan Library

Proyek ini dikembangkan menggunakan:
- Python 3.13
- Pandas
- NumPy
- Matplotlib
- SciPy
- CustomTkinter

## 6. Instalasi

Pastikan Python sudah terpasang pada komputer.

Clone repository:

```bash
git clone <URL_REPOSITORY>
cd uas-pds-energy-forecasting
```

Buat virtual environment:

```bash
python -m venv .venv
```

Aktifkan virtual environment pada Windows:

```powershell
.venv\Scripts\Activate.ps1
```

Instal seluruh dependency:

```bash
pip install -r requirements.txt
```

## 7. Cara Menjalankan Program

### A. Menjalankan Program Utama

Jalankan perintah berikut pada terminal:

```bash
python main.py
```

Program akan menjalankan proses analisis data, optimasi alpha, peramalan, evaluasi model, serta menghasilkan file visualisasi dan hasil perhitungan pada folder `outputs`.

### B. Menjalankan GUI

Untuk membuka aplikasi dashboard:

```bash
python gui.py
```

Pada antarmuka GUI, klik tombol **JALANKAN PERAMALAN** untuk memulai proses peramalan dan menampilkan hasil analisis.

GUI juga menyediakan fitur:
- Menampilkan informasi dataset dan nilai alpha optimal.
- Menampilkan metrik evaluasi SES.
- Membandingkan SES dengan Naive Forecasting.
- Menampilkan grafik aktual dan hasil peramalan.
- Membuka file hasil CSV.
- Membuka folder output.

## 8. Hasil Program

Program menghasilkan beberapa file pada folder `outputs`, antara lain:

| File | Keterangan |
|---|---|
| `prediction_results.csv` | Data aktual dan hasil peramalan |
| `model_comparison.csv` | Perbandingan metrik evaluasi model |
| `data_characteristics.csv` | Ringkasan karakteristik data |
| `weekly_consumption_profile.csv` | Profil konsumsi berdasarkan hari |
| `grafik_aktual_vs_prediksi_ses.png` | Grafik aktual dan prediksi SES |
| `perbandingan_ses_naive.png` | Visualisasi perbandingan model |

## 9. Pengembang

Proyek ini dikembangkan sebagai bagian dari tugas Ujian Akhir Semester mata kuliah Pemodelan dan Simulasi, Program Studi Informatika, Universitas Udayana.