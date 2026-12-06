from tkinter import messagebox
from pathlib import Path
import subprocess
import sys
import threading
import os

import pandas as pd
import customtkinter as ctk

from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import matplotlib.dates as mdates


# ============================================================
# 1. KONFIGURASI
# ============================================================

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "appliances_energy_daily_136days.csv"
MAIN_FILE = BASE_DIR / "main.py"
OUTPUT_DIR = BASE_DIR / "outputs"

ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("blue")

BG_COLOR = "#0B1120"
SIDEBAR_COLOR = "#111827"
CARD_COLOR = "#1E293B"
ACCENT_COLOR = "#3B82F6"
TEXT_COLOR = "#F8FAFC"
MUTED_COLOR = "#94A3B8"

root = ctk.CTk()
root.title("Energy Forecasting Dashboard")
root.geometry("1250x820")
root.minsize(1050, 700)
root.configure(fg_color=BG_COLOR)

is_running = False


# ============================================================
# 2. FUNGSI INFORMASI DATASET
# ============================================================

def load_dataset_info():
    try:
        df = pd.read_csv(DATA_PATH)
        df["Date"] = pd.to_datetime(df["Date"])

        training = df[df["Split"] == "Training"]
        testing = df[df["Split"] == "Testing"]

        dataset_info_label.configure(
            text=(
                f"{len(df)} observasi | "
                f"{len(training)} Training | "
                f"{len(testing)} Testing"
            )
        )

        period_label.configure(
            text=(
                f"{df['Date'].min():%d %b %Y} - "
                f"{df['Date'].max():%d %b %Y}"
            )
        )

    except Exception as error:
        dataset_info_label.configure(
            text="Informasi dataset tidak tersedia"
        )
        period_label.configure(text=str(error))


# ============================================================
# 3. MENJALANKAN PROGRAM UTAMA
# ============================================================

def run_forecasting():
    global is_running

    if is_running:
        return

    is_running = True
    run_button.configure(
        state="disabled",
        text="SEDANG MEMPROSES..."
    )

    status_label.configure(
        text="Menjalankan peramalan...",
        text_color="#FBBF24"
    )

    progress_bar.set(0)
    progress_bar.start()

    thread = threading.Thread(
        target=execute_program,
        daemon=True
    )
    thread.start()


def execute_program():
    global is_running

    try:
        result = subprocess.run(
            [sys.executable, str(MAIN_FILE)],
            cwd=BASE_DIR,
            capture_output=True,
            text=True,
            check=True
        )

        root.after(
            0,
            lambda: display_results(result.stdout)
        )

    except subprocess.CalledProcessError as error:
        error_message = error.stderr or error.stdout

        root.after(
            0,
            lambda: show_error(error_message)
        )

    except Exception as error:
        root.after(
            0,
            lambda: show_error(str(error))
        )


# ============================================================
# 4. MEMBACA DAN MENAMPILKAN HASIL
# ============================================================

def display_results(log_output):
    global is_running

    try:
        prediction_path = OUTPUT_DIR / "prediction_results.csv"
        comparison_path = OUTPUT_DIR / "model_comparison.csv"

        results = pd.read_csv(prediction_path)
        comparison = pd.read_csv(comparison_path)

        required_columns = [
            "Date", "Actual", "SES_Forecast",
            "Naive_Forecast", "Mean_Forecast"
        ]

        if not all(col in results.columns for col in required_columns):
            raise ValueError(
                "Kolom prediction_results.csv tidak sesuai."
            )

        results["Date"] = pd.to_datetime(results["Date"])

        ses = comparison[
            comparison["Metode"] == "Simple Exponential Smoothing"
        ].iloc[0]

        naive = comparison[
            comparison["Metode"] == "Naive Forecasting"
        ].iloc[0]
        mean = comparison[
            comparison["Metode"] == "Mean Forecasting"
        ].iloc[0]

        alpha = "-"

        for line in log_output.splitlines():
            if "alpha optimal" in line.lower():
                alpha = line.split(":")[-1].strip()
                break

        alpha_value_label.configure(text=alpha)

        mae_value.configure(text=f"{ses['MAE']:,.2f}")
        rmse_value.configure(text=f"{ses['RMSE']:,.2f}")
        mape_value.configure(text=f"{ses['MAPE']:.2f}%")

        naive_mae.configure(text=f"{naive['MAE']:,.2f}")
        naive_rmse.configure(text=f"{naive['RMSE']:,.2f}")
        naive_mape.configure(text=f"{naive['MAPE']:.2f}%")

        mean_mae.configure(text=f"{mean['MAE']:,.2f}")
        mean_rmse.configure(text=f"{mean['RMSE']:,.2f}")
        mean_mape.configure(text=f"{mean['MAPE']:.2f}%")

        # Mengisi nilai SES pada tabel perbandingan
        ses_mae_display.configure(
            text=f"{ses['MAE']:,.2f}"
        )

        ses_rmse_display.configure(
            text=f"{ses['RMSE']:,.2f}"
        )

        ses_mape_display.configure(
            text=f"{ses['MAPE']:.2f}%"
        )

        draw_chart(results)

        status_label.configure(
            text="Peramalan berhasil diselesaikan",
            text_color="#34D399"
        )

    except Exception as error:
        messagebox.showerror(
            "Kesalahan Membaca Hasil",
            str(error)
        )

        status_label.configure(
            text="Gagal menampilkan hasil",
            text_color="#F87171"
        )

    finally:
        progress_bar.stop()
        progress_bar.set(0)

        run_button.configure(
            state="normal",
            text="JALANKAN PERAMALAN"
        )

        is_running = False


# ============================================================
# 5. VISUALISASI GRAFIK
# ============================================================

def draw_chart(results):
    ax.clear()

    dates = results["Date"]

    ax.plot(
        dates,
        results["Actual"],
        color="#60A5FA",
        marker="o",
        markersize=5,
        linewidth=2,
        label="Aktual"
    )

    ax.plot(
        dates,
        results["SES_Forecast"],
        color="#F59E0B",
        linestyle="--",
        linewidth=2.5,
        label="Prediksi SES"
    )

    ax.plot(
        dates, results["Naive_Forecast"], color="#34D399",
        linestyle=":", linewidth=2.5, label="Naive Forecasting"
    )

    ax.plot(
        dates, results["Mean_Forecast"], color="#A78BFA",
        linestyle="-.", linewidth=2.5, label="Mean Forecasting"
    )

    ax.set_title(
        "Aktual vs Hasil Peramalan",
        color=TEXT_COLOR,
        fontsize=13,
        pad=15
    )

    ax.set_xlabel("Tanggal", color=MUTED_COLOR)
    ax.set_ylabel("Konsumsi Energi (Wh/hari)", color=MUTED_COLOR)

    ax.set_facecolor(CARD_COLOR)
    ax.tick_params(colors=MUTED_COLOR)

    for spine in ax.spines.values():
        spine.set_color("#475569")

    ax.grid(
        True,
        color="#475569",
        alpha=0.35,
        linestyle="--"
    )

    legend = ax.legend(
        facecolor=SIDEBAR_COLOR,
        edgecolor="#475569",
        labelcolor=TEXT_COLOR
    )

    ax.xaxis.set_major_formatter(
        mdates.DateFormatter("%d %b")
    )

    figure.autofmt_xdate()

    canvas.draw()


# ============================================================
# 6. FUNGSI BANTU
# ============================================================

def show_error(error):
    global is_running

    progress_bar.stop()
    progress_bar.set(0)

    run_button.configure(
        state="normal",
        text="JALANKAN PERAMALAN"
    )

    status_label.configure(
        text="Terjadi kesalahan saat menjalankan program",
        text_color="#F87171"
    )

    is_running = False

    messagebox.showerror(
        "Kesalahan Program",
        str(error)
    )


def open_output_folder():
    OUTPUT_DIR.mkdir(exist_ok=True)
    os.startfile(OUTPUT_DIR)


def open_prediction_file():
    file_path = OUTPUT_DIR / "prediction_results.csv"

    if file_path.exists():
        os.startfile(file_path)
    else:
        messagebox.showwarning(
            "File Tidak Ditemukan",
            "Jalankan peramalan terlebih dahulu."
        )


# ============================================================
# 7. LAYOUT UTAMA
# ============================================================

root.grid_columnconfigure(1, weight=1)
root.grid_rowconfigure(0, weight=1)


# ============================================================
# SIDEBAR
# ============================================================

sidebar = ctk.CTkFrame(
    root,
    width=235,
    corner_radius=0,
    fg_color=SIDEBAR_COLOR
)

sidebar.grid(row=0, column=0, sticky="nsew")
sidebar.grid_propagate(False)

logo_label = ctk.CTkLabel(
    sidebar,
    text="⚡ ENERGY",
    font=("Segoe UI", 25, "bold"),
    text_color="#60A5FA"
)
logo_label.pack(pady=(35, 5))

logo_subtitle = ctk.CTkLabel(
    sidebar,
    text="FORECASTING SYSTEM",
    font=("Segoe UI", 10, "bold"),
    text_color=MUTED_COLOR
)
logo_subtitle.pack(pady=(0, 40))

nav_label = ctk.CTkLabel(
    sidebar,
    text="MENU UTAMA",
    font=("Segoe UI", 10, "bold"),
    text_color=MUTED_COLOR
)
nav_label.pack(anchor="w", padx=25, pady=(0, 12))

nav_dashboard = ctk.CTkButton(
    sidebar,
    text="▣   Dashboard",
    anchor="w",
    height=42,
    fg_color="#1D4ED8",
    hover_color="#2563EB",
    font=("Segoe UI", 13, "bold")
)
nav_dashboard.pack(fill="x", padx=15)

nav_model = ctk.CTkLabel(
    sidebar,
    text="MODEL: SIMPLE EXPONENTIAL SMOOTHING",
    wraplength=190,
    justify="left",
    font=("Segoe UI", 11),
    text_color=MUTED_COLOR
)
nav_model.pack(anchor="w", padx=25, pady=(25, 5))

sidebar_bottom = ctk.CTkLabel(
    sidebar,
    text="UAS PEMODELAN DAN SIMULASI\nInformatika",
    justify="left",
    font=("Segoe UI", 11),
    text_color=MUTED_COLOR
)
sidebar_bottom.pack(side="bottom", anchor="w", padx=22, pady=25)


# ============================================================
# AREA KONTEN
# ============================================================

content = ctk.CTkScrollableFrame(
    root,
    fg_color=BG_COLOR,
    corner_radius=0
)

content.grid(row=0, column=1, sticky="nsew", padx=25, pady=20)

content.grid_columnconfigure((0, 1, 2), weight=1)


# ============================================================
# HEADER
# ============================================================

header = ctk.CTkFrame(
    content,
    fg_color="transparent"
)
header.grid(
    row=0,
    column=0,
    columnspan=3,
    sticky="ew",
    pady=(0, 20)
)

header.grid_columnconfigure(0, weight=1)

title = ctk.CTkLabel(
    header,
    text="Dashboard Peramalan Energi",
    font=("Segoe UI", 25, "bold"),
    text_color=TEXT_COLOR
)
title.grid(row=0, column=0, sticky="w")

subtitle = ctk.CTkLabel(
    header,
    text="Analisis konsumsi energi rumah tangga menggunakan SES",
    font=("Segoe UI", 12),
    text_color=MUTED_COLOR
)
subtitle.grid(row=1, column=0, sticky="w", pady=(5, 0))


# ============================================================
# INFORMASI DATASET
# ============================================================

dataset_card = ctk.CTkFrame(
    content,
    fg_color=CARD_COLOR,
    corner_radius=12
)

dataset_card.grid(
    row=1,
    column=0,
    columnspan=3,
    sticky="ew",
    pady=(0, 18)
)

dataset_card.grid_columnconfigure((0, 1), weight=1)

ctk.CTkLabel(
    dataset_card,
    text="INFORMASI DATASET",
    font=("Segoe UI", 12, "bold"),
    text_color="#60A5FA"
).grid(row=0, column=0, columnspan=2, sticky="w", padx=20, pady=(15, 8))

dataset_info_label = ctk.CTkLabel(
    dataset_card,
    text="Memuat informasi dataset...",
    font=("Segoe UI", 13),
    text_color=TEXT_COLOR
)
dataset_info_label.grid(row=1, column=0, sticky="w", padx=20, pady=5)

period_label = ctk.CTkLabel(
    dataset_card,
    text="-",
    font=("Segoe UI", 12),
    text_color=MUTED_COLOR
)
period_label.grid(row=1, column=1, sticky="e", padx=20, pady=5)

ctk.CTkLabel(
    dataset_card,
    text="Nilai alpha optimal",
    font=("Segoe UI", 11),
    text_color=MUTED_COLOR
).grid(row=2, column=0, sticky="w", padx=20, pady=(10, 0))

alpha_value_label = ctk.CTkLabel(
    dataset_card,
    text="-",
    font=("Segoe UI", 18, "bold"),
    text_color=TEXT_COLOR
)
alpha_value_label.grid(row=3, column=0, sticky="w", padx=20, pady=(0, 15))


# ============================================================
# TOMBOL JALANKAN PROGRAM
# ============================================================

action_frame = ctk.CTkFrame(
    content,
    fg_color="transparent"
)

action_frame.grid(
    row=2,
    column=0,
    columnspan=3,
    sticky="ew",
    pady=(0, 18)
)

run_button = ctk.CTkButton(
    action_frame,
    text="JALANKAN PERAMALAN",
    command=run_forecasting,
    height=43,
    width=220,
    corner_radius=8,
    fg_color=ACCENT_COLOR,
    hover_color="#2563EB",
    font=("Segoe UI", 12, "bold")
)
run_button.pack(side="left")

status_label = ctk.CTkLabel(
    action_frame,
    text="Siap menjalankan program",
    font=("Segoe UI", 11),
    text_color=MUTED_COLOR
)
status_label.pack(side="left", padx=18)

progress_bar = ctk.CTkProgressBar(
    content,
    mode="indeterminate",
    progress_color=ACCENT_COLOR,
    height=5
)
progress_bar.grid(
    row=3,
    column=0,
    columnspan=3,
    sticky="ew",
    pady=(0, 18)
)
progress_bar.set(0)


# ============================================================
# KARTU METRIK
# ============================================================

def create_metric_card(parent, column, title, initial_value):
    card = ctk.CTkFrame(
        parent,
        fg_color=CARD_COLOR,
        corner_radius=12
    )

    card.grid(
        row=4,
        column=column,
        sticky="nsew",
        padx=5,
        pady=(0, 18)
    )

    ctk.CTkLabel(
        card,
        text=title,
        font=("Segoe UI", 12, "bold"),
        text_color=MUTED_COLOR
    ).pack(anchor="w", padx=16, pady=(15, 8))

    value = ctk.CTkLabel(
        card,
        text=initial_value,
        font=("Segoe UI", 23, "bold"),
        text_color=TEXT_COLOR
    )
    value.pack(anchor="w", padx=16, pady=(0, 15))

    return value


mae_value = create_metric_card(
    content, 0, "MAE - SES", "-"
)

rmse_value = create_metric_card(
    content, 1, "RMSE - SES", "-"
)

mape_value = create_metric_card(
    content, 2, "MAPE - SES", "-"
)


# ============================================================
# PERBANDINGAN MODEL
# ============================================================

comparison_card = ctk.CTkFrame(
    content,
    fg_color=CARD_COLOR,
    corner_radius=12
)

comparison_card.grid(
    row=5,
    column=0,
    columnspan=3,
    sticky="ew",
    pady=(0, 18)
)

comparison_card.grid_columnconfigure((0, 1, 2, 3), weight=1)

ctk.CTkLabel(
    comparison_card,
    text="PERBANDINGAN MODEL",
    font=("Segoe UI", 12, "bold"),
    text_color="#60A5FA"
).grid(row=0, column=0, columnspan=4, sticky="w", padx=18, pady=15)

comparison_headers = ["Metode", "MAE", "RMSE", "MAPE"]

for col, header_text in enumerate(comparison_headers):
    ctk.CTkLabel(
        comparison_card,
        text=header_text,
        font=("Segoe UI", 11, "bold"),
        text_color=MUTED_COLOR
    ).grid(row=1, column=col, padx=10, pady=8, sticky="w")

ctk.CTkLabel(
    comparison_card,
    text="Naive Forecasting",
    font=("Segoe UI", 11),
    text_color=TEXT_COLOR
).grid(row=2, column=0, padx=18, pady=10, sticky="w")

naive_mae = ctk.CTkLabel(
    comparison_card, text="-", text_color=TEXT_COLOR
)
naive_mae.grid(row=2, column=1, padx=10)

naive_rmse = ctk.CTkLabel(
    comparison_card, text="-", text_color=TEXT_COLOR
)
naive_rmse.grid(row=2, column=2, padx=10)

naive_mape = ctk.CTkLabel(
    comparison_card, text="-", text_color=TEXT_COLOR
)
naive_mape.grid(row=2, column=3, padx=10)

ctk.CTkLabel(
    comparison_card,
    text="Simple Exponential Smoothing",
    font=("Segoe UI", 11, "bold"),
    text_color="#60A5FA"
).grid(row=3, column=0, padx=18, pady=(5, 18), sticky="w")

# Nilai metrik SES pada tabel perbandingan
ses_mae_display = ctk.CTkLabel(
    comparison_card,
    text="-",
    font=("Segoe UI", 11, "bold"),
    text_color="#60A5FA"
)
ses_mae_display.grid(row=3, column=1, padx=10, pady=(5, 18))

ses_rmse_display = ctk.CTkLabel(
    comparison_card,
    text="-",
    font=("Segoe UI", 11, "bold"),
    text_color="#60A5FA"
)
ses_rmse_display.grid(row=3, column=2, padx=10, pady=(5, 18))

ses_mape_display = ctk.CTkLabel(
    comparison_card,
    text="-",
    font=("Segoe UI", 11, "bold"),
    text_color="#60A5FA"
)
ses_mape_display.grid(row=3, column=3, padx=10, pady=(5, 18))

ctk.CTkLabel(
    comparison_card, text="Mean Forecasting",
    font=("Segoe UI", 11), text_color="#A78BFA"
).grid(row=4, column=0, padx=18, pady=(0, 18), sticky="w")

mean_mae = ctk.CTkLabel(comparison_card, text="-", text_color=TEXT_COLOR)
mean_mae.grid(row=4, column=1, padx=10, pady=(0, 18))
mean_rmse = ctk.CTkLabel(comparison_card, text="-", text_color=TEXT_COLOR)
mean_rmse.grid(row=4, column=2, padx=10, pady=(0, 18))
mean_mape = ctk.CTkLabel(comparison_card, text="-", text_color=TEXT_COLOR)
mean_mape.grid(row=4, column=3, padx=10, pady=(0, 18))


# ============================================================
# GRAFIK
# ============================================================

chart_card = ctk.CTkFrame(
    content,
    fg_color=CARD_COLOR,
    corner_radius=12
)

chart_card.grid(
    row=6,
    column=0,
    columnspan=3,
    sticky="nsew",
    pady=(0, 18)
)

chart_card.grid_columnconfigure(0, weight=1)
chart_card.grid_rowconfigure(1, weight=1)

ctk.CTkLabel(
    chart_card,
    text="VISUALISASI AKTUAL VS HASIL PERAMALAN",
    font=("Segoe UI", 12, "bold"),
    text_color="#60A5FA"
).grid(row=0, column=0, sticky="w", padx=18, pady=15)

figure = Figure(
    figsize=(10, 4.2),
    dpi=100,
    facecolor=CARD_COLOR
)

ax = figure.add_subplot(111)
ax.set_facecolor(CARD_COLOR)

ax.tick_params(colors=MUTED_COLOR)
ax.set_title(
    "Aktual vs Hasil Peramalan",
    color=TEXT_COLOR
)

for spine in ax.spines.values():
    spine.set_color("#475569")

canvas = FigureCanvasTkAgg(
    figure,
    master=chart_card
)

canvas.get_tk_widget().grid(
    row=1,
    column=0,
    sticky="nsew",
    padx=12,
    pady=(0, 15)
)


# ============================================================
# TOMBOL OUTPUT
# ============================================================

output_frame = ctk.CTkFrame(
    content,
    fg_color="transparent"
)

output_frame.grid(
    row=7,
    column=0,
    columnspan=3,
    sticky="ew",
    pady=(0, 20)
)

ctk.CTkButton(
    output_frame,
    text="BUKA HASIL CSV",
    command=open_prediction_file,
    width=180,
    height=38,
    fg_color="#1D4ED8",
    hover_color="#2563EB"
).pack(side="left", padx=(0, 10))

ctk.CTkButton(
    output_frame,
    text="BUKA FOLDER OUTPUT",
    command=open_output_folder,
    width=190,
    height=38,
    fg_color="#334155",
    hover_color="#475569"
).pack(side="left")


# ============================================================
# 8. INISIALISASI APLIKASI
# ============================================================

load_dataset_info()

root.mainloop()