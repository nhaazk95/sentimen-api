import pandas as pd
from sklearn.metrics import cohen_kappa_score, accuracy_score, f1_score, recall_score, precision_score

# 1. Load label pakar 1 dan pakar 2
p1 = pd.read_csv("data_berlabel_pakar1.csv")
p2 = pd.read_csv("data_berlabel_pakar2.csv")   # sesuaikan nama file

# pastikan kolom review_id ada dan unik
p1 = p1.drop_duplicates("review_id")
p2 = p2.drop_duplicates("review_id")

# 2. Gabungkan berdasarkan review_id
df = p1.merge(
    p2[["review_id", "label_pakar2"]],
    on="review_id",
    how="inner"
)

# normalisasi label
for col in ["label_pakar1", "label_pakar2", "label_dataset"]:
    if col in df.columns:
        df[col] = df[col].astype(str).str.strip().str.capitalize()

# 3. Hitung Cohen's Kappa
# Jika hanya 106 sampel yang dinilai dua pakar, filter dulu:
# sampel_106 = df[df["review_id"].isin(daftar_106_id)]
kappa = cohen_kappa_score(df["label_pakar1"], df["label_pakar2"])
agree = (df["label_pakar1"] == df["label_pakar2"]).mean()

print("Jumlah sampel overlap :", len(df))
print("Persentase sepakat    :", round(agree * 100, 2), "%")
print("Cohen's Kappa         :", round(kappa, 4))

# 4. Buat label konsensus
# Aturan sederhana: jika sama -> pakai itu; jika beda -> isi manual/adjudikasi
def konsensus(row):
    if row["label_pakar1"] == row["label_pakar2"]:
        return row["label_pakar1"]
    return None  # nanti diisi hasil adjudikasi

df["label_konsensus"] = df.apply(konsensus, axis=1)

# cek berapa yang belum konsensus
print("Belum konsensus (perlu adjudikasi):", df["label_konsensus"].isna().sum())
print(df[df["label_konsensus"].isna()][["review_id", "text", "label_pakar1", "label_pakar2"]].head())

# 5. Simpan hasil Kappa & konsensus
df.to_csv("data_pakar_konsensus.csv", index=False)