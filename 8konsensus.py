import pandas as pd
from sklearn.metrics import cohen_kappa_score

# 1. Load data pakar
p1 = pd.read_csv("data_berlabel_pakar1.csv")
p2 = pd.read_csv("data_berlabel_pakar2.csv")

p1 = p1.drop_duplicates("review_id")
p2 = p2.drop_duplicates("review_id")

# 2. Gabung
df = p1.merge(p2[["review_id", "label_pakar2"]], on="review_id", how="inner")

for c in ["label_pakar1", "label_pakar2"]:
    df[c] = df[c].astype(str).str.strip().str.capitalize()

# 3. Kappa + konsensus sementara
print("Jumlah sampel:", len(df))
print("Agreement    :", round((df["label_pakar1"] == df["label_pakar2"]).mean() * 100, 2), "%")
print("Kappa        :", round(cohen_kappa_score(df["label_pakar1"], df["label_pakar2"]), 4))

df["label_konsensus"] = None
mask = df["label_pakar1"] == df["label_pakar2"]
df.loc[mask, "label_konsensus"] = df.loc[mask, "label_pakar1"]

# 4. Ambil yang belum sepakat — TAMPILKAN SEMUA TANPA TERPOTONG
dis = df[~mask].copy().reset_index(drop=True)

pd.set_option("display.max_colwidth", None)   # jangan potong teks
pd.set_option("display.width", 200)

print("\n=== DATA BELUM SEPAKAT: ", len(dis), "===\n")
print(dis[["review_id", "rs_name", "rating", "text", "label_pakar1", "label_pakar2"]].to_string(index=False))

# 5. Ekspor untuk adjudikasi (label_final & alasan masih kosong)
adj = dis[["review_id", "rs_name", "rating", "text", "label_pakar1", "label_pakar2"]].copy()
adj["label_final"] = ""    # diisi pakar setelah diskusi
adj["alasan"] = ""         # alasan adjudikasi

adj.to_csv("adjudikasi_8.csv", index=False, encoding="utf-8-sig")
print("\n[OK] File 'adjudikasi_8.csv' dibuat. Isi kolom label_final + alasan.")