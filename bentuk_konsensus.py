import pandas as pd
from sklearn.metrics import cohen_kappa_score

p1 = pd.read_csv("data_berlabel_pakar1.csv")
p2 = pd.read_csv("data_berlabel_pakar2.csv")
adj = pd.read_csv("adjudikasi_8.csv")

p1 = p1.drop_duplicates("review_id")
p2 = p2.drop_duplicates("review_id")

df = p1.merge(p2[["review_id", "label_pakar2"]], on="review_id", how="inner")

for c in ["label_pakar1", "label_pakar2"]:
    df[c] = df[c].astype(str).str.strip().str.capitalize()

# isi label_konsensus
mask = df["label_pakar1"] == df["label_pakar2"]
df["label_konsensus"] = None
df.loc[mask, "label_konsensus"] = df.loc[mask, "label_pakar1"]
df["status_konsensus"] = mask.map({True: "sepakat", False: "adjudikasi"})

# gabungkan adjudikasi
adj["label_final"] = adj["label_final"].astype(str).str.strip().str.capitalize()
df = df.merge(adj[["review_id", "label_final", "alasan"]], on="review_id", how="left")
df.loc[df["label_konsensus"].isna(), "label_konsensus"] = df["label_final"]

print("Sisa NaN label_konsensus:", df["label_konsensus"].isna().sum())
print("Distribusi label_konsensus:\n", df["label_konsensus"].value_counts())

df.to_csv("test_ground_truth_konsensus.csv", index=False, encoding="utf-8-sig")
print("[OK] test_ground_truth_konsensus.csv dibuat.")