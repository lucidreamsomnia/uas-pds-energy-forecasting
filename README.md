# uas-pds-energy-forecasting

# Peramalan Konsumsi Energi Rumah Tangga

Aplikasi peramalan konsumsi energi rumah tangga menggunakan metode **Simple Exponential Smoothing (SES)** dengan optimasi parameter alpha dan evaluasi hasil menggunakan MAE, RMSE, serta MAPE.

Proyek ini dibuat untuk memenuhi tugas Ujian Akhir Semester (UAS) mata kuliah **Pemodelan dan Simulasi**.

## 1. Deskripsi Proyek

Proyek ini bertujuan menerapkan metode peramalan deret waktu untuk memperkirakan konsumsi energi rumah tangga berdasarkan data historis.

Metode utama yang digunakan adalah Simple Exponential Smoothing (SES). Nilai parameter smoothing (alpha) dioptimalkan menggunakan pendekatan minimisasi Sum of Squared Errors (SSE) pada data training.

Hasil peramalan SES kemudian dibandingkan dengan Naive Forecasting dan Mean Forecasting. Ketiga metode dievaluasi pada periode testing yang sama menggunakan MAE, RMSE, dan MAPE.

Aplikasi menyediakan dua cara penggunaan:
- **Program utama (CLI):** menjalankan proses analisis dan peramalan melalui terminal.
- **Antarmuka GUI:** menampilkan hasil peramalan, metrik evaluasi, perbandingan model, dan visualisasi melalui dashboard berbasis CustomTkinter.

## 2. Metode yang Digunakan

### Simple Exponential Smoothing (SES)

SES merupakan metode peramalan deret waktu yang memberikan bobot lebih besar pada pengamatan terbaru melalui parameter smoothing alpha.

Nilai alpha dioptimalkan berdasarkan data training dengan meminimalkan SSE.

### Naive Forecasting

Naive Forecasting digunakan sebagai metode pembanding dengan menggunakan nilai aktual terakhir pada data training sebagai prediksi untuk seluruh periode testing.

### Mean Forecasting

Mean Forecasting menggunakan rata-rata seluruh nilai pada data training sebagai prediksi konstan untuk setiap periode testing. Metode ini menjadi pembanding sederhana untuk menilai apakah SES memberikan peningkatan dibandingkan ramalan berbasis rata-rata historis.

### Evaluasi Model

Kinerja model dievaluasi menggunakan tiga metrik:
- **MAE (Mean Absolute Error)**
- **RMSE (Root Mean Squared Error)**
- **MAPE (Mean Absolute Percentage Error)**

## 3. Dataset

Dataset yang digunakan adalah **Appliances Energy Prediction** dari UCI Machine Learning Repository:
https://archive.ics.uci.edu/dataset/374/appliances+energy+prediction

Sitasi: Candanedo, L. M., Feldheim, V., & Deramaix, D. (2017). *Data driven prediction models of energy use of appliances in a low-energy house.* Energy and Buildings, 140, 81-97.

Data asli (`data/energydata_complete.csv`) berisi 19.735 pencatatan dengan interval 10 menit, dari 11 Januari 2016 pukul 17:00 sampai 27 Mei 2016 pukul 18:00. Variabel yang dipakai adalah `Appliances` (konsumsi energi peralatan rumah tangga, Wh).

### Praproses

Praproses dilakukan oleh `preprocess.py` dengan langkah berikut:
1. Menjumlahkan `Appliances` per hari sehingga diperoleh konsumsi harian (Wh/hari).
2. Membuang hari yang pencatatannya tidak lengkap (kurang dari 144 pencatatan per hari), yaitu **11 Januari 2016** (42 pencatatan) dan **27 Mei 2016** (109 pencatatan). Jika dipertahankan, total harian kedua hari ini jauh lebih kecil dan tidak sebanding dengan hari lainnya.
3. Membagi data secara kronologis menjadi 80% training dan 20% testing.

Hasil praproses:
- Total observasi: 136 hari
- Data training: 109 observasi (80%)
- Data testing: 27 observasi (20%)
- Periode pengamatan: 12 Januari 2016 - 26 Mei 2016

File hasil praproses: `appliances_energy_daily_136days.csv`

Untuk membuat ulang file tersebut dari data asli:

```bash
python preprocess.py
```

## 4. Struktur Proyek

```text
uas-pds-energy-forecasting/
│
├── data/
│   └── energydata_complete.csv
│
├── outputs/
│   ├── data_characteristics.csv
│   ├── grafik_aktual_vs_prediksi_ses.png
│   ├── grafik_historis_konsumsi.png
│   ├── iqr_outliers.csv
│   ├── model_comparison.csv
│   ├── perbandingan_ses_naive.png
│   ├── perbandingan_tiga_metode.png
│   ├── prediction_results.csv
│   ├── ses_error_analysis.csv
│   └── weekly_consumption_profile.csv
│
├── appliances_energy_daily_136days.csv
├── preprocess.py
├── main.py
├── gui.py
├── README.md
├── requirements.txt
└── .gitignore
```

## 5. Teknologi dan Library

Proyek ini dikembangkan dan diuji menggunakan:
- Python 3.13.14
- Pandas
- NumPy
- Matplotlib
- SciPy
- CustomTkinter

## 6. Instalasi

Pastikan Python sudah terpasang pada komputer.

Clone repository:

```bash
git clone https://github.com/lucidreamsomnia/uas-pds-energy-forecasting.git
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

(Opsional) Membuat ulang dataset harian dari data asli:

```bash
python preprocess.py
```

Menjalankan analisis dan peramalan:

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
- Membandingkan SES, Naive Forecasting, dan Mean Forecasting.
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
| `perbandingan_ses_naive.png` | Visualisasi perbandingan aktual dan metode pembanding |
| `perbandingan_tiga_metode.png` | Grafik SES, Naive, dan Mean pada periode testing |
| `grafik_historis_konsumsi.png` | Grafik seluruh data harian dengan batas training/testing |
| `ses_error_analysis.csv` | Urutan kesalahan absolut SES dan kontribusinya |
| `iqr_outliers.csv` | Observasi yang terdeteksi sebagai kandidat outlier IQR |

## 9. Ringkasan Hasil Pengujian

Hasil pengujian pada 27 observasi testing:

| Metode | MAE (Wh/hari) | RMSE (Wh/hari) | MAPE |
|---|---:|---:|---:|
| Simple Exponential Smoothing | 3.097,85 | 4.078,40 | 22,92% |
| Naive Forecasting | 4.249,26 | 4.732,69 | 34,53% |
| Mean Forecasting | 3.144,14 | 4.095,95 | 23,56% |

Parameter alpha SES hasil optimasi training adalah 0,02699028. Hasil ini menunjukkan SES memperoleh error terendah pada pembagian data yang digunakan, tetapi perbedaannya terhadap Mean Forecasting relatif kecil. Kesimpulan dibatasi pada periode testing ini.

## 10. Catatan Penggunaan

- GUI menggunakan CustomTkinter dan ditujukan untuk lingkungan desktop. Fitur membuka file/folder menggunakan `os.startfile()`, sehingga fungsi tersebut khusus Windows.
- Analisis tren, profil hari, autokorelasi, dan kandidat outlier merupakan analisis eksploratif terhadap seluruh deret data. Analisis tersebut tidak digunakan untuk mengoptimalkan alpha.
- Peramalan testing SES, Naive, dan Mean bersifat multi-step dengan nilai prediksi konstan sepanjang horizon testing.

## 11. Pengembang

Proyek ini dikembangkan sebagai bagian dari tugas Ujian Akhir Semester mata kuliah Pemodelan dan Simulasi, Program Studi Informatika, Universitas Udayana.
