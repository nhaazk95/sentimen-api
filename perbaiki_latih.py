import pandas as pd

df = pd.read_csv("train_label_final.csv")

# ---------- 1) Samakan label_final ke label_final_pakar ----------
df["label_final_old"] = df["label_final"]
df["label_final"] = df["label_final_pakar"]

# ---------- 2) Perbaikan semantik (teks jelas salah) ----------
manual_fixes = {
    "Perawatnya galak ga ramah sama sekali": "Negatif",
    # tambahkan di sini kalau hasil diskusi dengan pembimbing menyetujui Darwin Adler → Negatif
    # atau baris lain yang disepakati.
}

for teks, new_label in manual_fixes.items():
    mask = df["teks"].astype(str).str.strip() == teks.strip()
    if mask.any():
        df.loc[mask, "label_final"] = new_label
        df.loc[mask, "label_final_pakar"] = new_label
        df.loc[mask, "label_pakar1"] = new_label
        df.loc[mask, "label_pakar2"] = new_label

# ---------- 3) Laporan perubahan ----------
changed = df[df["label_final_old"] != df["label_final"]]
print(f"Jumlah baris diubah: {len(changed)}")
print(changed[["teks", "label_final_old", "label_final"]].to_string(index=False))

print("\nDistribusi label_final baru:")
print(df["label_final"].value_counts())

# ---------- 4) Simpan ----------
df.drop(columns=["label_final_old"]).to_csv("train_label_final_v2.csv", index=False)
print("\n[OK] train_label_final_v2.csv ditulis.")