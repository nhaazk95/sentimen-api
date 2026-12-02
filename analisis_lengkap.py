import os
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ============================================================
# KONFIGURASI
# ============================================================
TRAIN_FILE = "train_fixed.csv"
TEST_FILE  = "test2_final_no_dup.csv"
OUT        = "hasil_visual_raw"
os.makedirs(OUT, exist_ok=True)

LABELS = ["negatif", "netral", "positif"]
ID = {"negatif": "Negatif", "netral": "Netral", "positif": "Positif"}
WARNA = {"negatif": "#d9534f", "netral": "#f0ad4e", "positif": "#5cb85c"}

# ============================================================
# LOAD DATA & EKSTRAKSI TAHUN
# ============================================================
print("[INFO] Memuat dan memproses data waktu...")
train = pd.read_csv(TRAIN_FILE)
test  = pd.read_csv(TEST_FILE)

# Standarisasi kolom
train = train.rename(columns={"teks": "text", "label_final": "label", "tanggal_ulasan": "tanggal"})
test  = test.rename(columns={"published_at": "tanggal"})

# Konversi ke datetime dan ambil tahun
train["tanggal"] = pd.to_datetime(train["tanggal"], errors="coerce")
test["tanggal"]  = pd.to_datetime(test["tanggal"], errors="coerce", utc=True).dt.tz_localize(None)

# Gabungkan data (hanya ambil kolom yang diperlukan)
df_all = pd.concat([train[["tanggal", "label"]], test[["tanggal", "label"]]], ignore_index=True)

# Bersihkan label (lowercase dan ambil yang valid)
df_all["label"] = df_all["label"].astype(str).str.lower().str.strip()
df_all = df_all[df_all["label"].isin(LABELS)]

# Buang data yang tanggalnya tidak valid (NaT)
df_all = df_all.dropna(subset=["tanggal"])

# Ambil tahun
df_all["tahun"] = df_all["tanggal"].dt.year.astype(int)

# ============================================================
# MENGHITUNG DATA UNTUK PLOT
# ============================================================
# 1. Hitung Total Ulasan per Tahun (untuk Bar Chart)
total_per_tahun = df_all.groupby("tahun").size()

# 2. Hitung Jumlah per Sentimen per Tahun (untuk Line Chart)
sentimen_per_tahun = pd.crosstab(df_all["tahun"], df_all["label"])

# Pastikan semua tahun dari total_per_tahun ada di sentimen_per_tahun
sentimen_per_tahun = sentimen_per_tahun.reindex(total_per_tahun.index, fill_value=0)

# ============================================================
# MEMBUAT GRAFIK GABUNGAN
# ============================================================
print("[INFO] Membuat grafik tren tahunan...")
fig, ax = plt.subplots(figsize=(12, 6))

# A. Plot Bar Chart (Total Ulasan)
bars = ax.bar(total_per_tahun.index, total_per_tahun.values, 
              color="#5b8db8", alpha=0.4, label="Total Ulasan", width=0.6)

# Tambahkan label teks di atas bar
for bar, val in zip(bars, total_per_tahun.values):
    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 50, 
            f"{val:,}", ha='center', va='bottom', fontsize=9, fontweight='bold', color="#333")

# B. Plot Line Chart (Tren Sentimen)
for label in LABELS:
    if label in sentimen_per_tahun.columns:
        ax.plot(sentimen_per_tahun.index, sentimen_per_tahun[label], 
                marker='o', markersize=6, linewidth=2, 
                color=WARNA[label], label=ID[label])

# C. Kustomisasi Tampilan
ax.set_title("Total dan Tren Distribusi Sentimen Ulasan per Tahun", fontsize=14, fontweight="bold", pad=15)
ax.set_xlabel("Tahun", fontsize=12)
ax.set_ylabel("Jumlah Ulasan", fontsize=12)

# Set X-axis agar menampilkan semua tahun secara berurutan
ax.set_xticks(total_per_tahun.index)
ax.tick_params(axis='x', rotation=45)

# Tambahkan grid agar memudahkan pembacaan
ax.grid(axis='y', linestyle='--', alpha=0.7)
ax.set_axisbelow(True)

# Gabungkan legenda dari bar dan line
handles, labels = ax.get_legend_handles_labels()
# Urutkan legenda agar rapi (Total, Negatif, Netral, Positif)
order = [0, 1, 2, 3] 
ax.legend([handles[i] for i in order], [labels[i] for i in order], 
          title="Keterangan", loc='upper left', framealpha=0.9)

plt.tight_layout()
plt.savefig(os.path.join(OUT, "4_tren_tahunan_gabungan.png"), dpi=150)
plt.close()

print(f"\n[SUKSES] Grafik gabungan disimpan di '{OUT}/4_tren_tahunan_gabungan.png'")