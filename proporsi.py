import os
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ============================================================
# KONFIGURASI
# ============================================================
TRAIN_FILE = "train_fixed.csv"
OUT        = "hasil_visual_keseluruhan"
os.makedirs(OUT, exist_ok=True)

print("[INFO] Memuat data latih...")
train = pd.read_csv(TRAIN_FILE)

# Standarisasi nama kolom
train = train.rename(columns={
    "teks": "text", 
    "label_final": "label", 
    "rs": "rs_name", 
    "tanggal_ulasan": "tanggal"
})

# Bersihkan label (lowercase dan pastikan valid)
train["label"] = train["label"].astype(str).str.lower().str.strip()
train = train[train["label"].isin(["negatif", "netral", "positif"])]

# Konversi tanggal untuk memastikan rentang Juli 2013 - Oktober 2026
train["tanggal"] = pd.to_datetime(train["tanggal"], errors="coerce")
train = train.dropna(subset=["tanggal"])

# Filter tanggal (Juli 2013 s/d Oktober 2026)
start_date = pd.to_datetime("2013-07-01")
end_date   = pd.to_datetime("2026-10-31")
train = train[(train["tanggal"] >= start_date) & (train["tanggal"] <= end_date)]

print(f"[INFO] Total ulasan data latih dalam rentang waktu: {len(train):,}")

# ============================================================
# MENGHITUNG PROPORSI NEGATIF PER RUMAH SAKIT
# ============================================================
print("[INFO] Menghitung proporsi ulasan negatif per RS...")

# Agregasi data
rs_stats = train.groupby("rs_name").agg(
    total=("label", "size"),
    neg=("label", lambda s: (s == "negatif").sum())
).reset_index()

# Filter minimal 10 ulasan agar persentase tidak bias
rs_stats = rs_stats[rs_stats["total"] >= 10].copy()

# Hitung persentase negatif
rs_stats["pct_neg"] = (rs_stats["neg"] / rs_stats["total"]) * 100

# Urutkan dari persentase tertinggi ke terendah (untuk barh, urutan dibalik agar tertinggi di atas)
rs_stats = rs_stats.sort_values("pct_neg", ascending=True)

# ============================================================
# MEMBUAT GRAFIK
# ============================================================
print("[INFO] Membuat grafik...")
fig, ax = plt.subplots(figsize=(10, 7))

# Plot bar horizontal
bars = ax.barh(rs_stats["rs_name"], rs_stats["pct_neg"], color="#d9534f", edgecolor='white', linewidth=1.2)

# Tambahkan teks persentase dan jumlah ulasan di ujung bar
for bar, (pct, n) in zip(bars, zip(rs_stats["pct_neg"], rs_stats["neg"])):
    ax.text(bar.get_width() + 0.5, bar.get_y() + bar.get_height()/2, 
            f"{pct:.1f}% (n={n:,})", va="center", fontsize=9)

# Kustomisasi Judul dan Label
ax.set_title("Proporsi Ulasan Negatif per Rumah Sakit (Data Latih)", 
             fontweight="bold", pad=15, fontsize=14)
ax.set_xlabel("Persentase Ulasan Negatif (%)", fontsize=12)
ax.set_ylabel("Nama Rumah Sakit", fontsize=12)

# Atur batas sumbu X agar teks tidak terpotong
ax.set_xlim(0, max(rs_stats["pct_neg"]) * 1.15)

# Rapikan label sumbu Y
for tick in ax.get_yticklabels():
    tick.set_fontsize(10)

plt.tight_layout()
plt.savefig(os.path.join(OUT, "proporsi_negatif_data_latih.png"), dpi=150)
plt.close()

print(f"\n[SUKSES] Grafik berhasil disimpan di '{OUT}/proporsi_negatif_data_latih.png'")