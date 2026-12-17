import pandas as pd
v2 = pd.read_csv("test_ground_truth_konsensus.csv")      # ground truth asli
v3 = pd.read_csv("test_ground_truth_konsensus_v3.csv")   # yang sudah dimodifikasi

# cocokkan per review_id
m = v2.merge(v3[["review_id","label_konsensus","label_pakar1","label_pakar2"]],
             on="review_id", suffixes=("_v2","_v3"))
diff = m[m["label_konsensus_v2"] != m["label_konsensus_v3"]]
print(f"Total beda v2 vs v3: {len(diff)}  (dari {len(m)} baris)")

# cek pakar asli
p1 = pd.read_csv("data_berlabel_pakar1.csv").drop_duplicates("review_id")[["review_id","label_pakar1"]]
p2 = pd.read_csv("data_berlabel_pakar2.csv").drop_duplicates("review_id")[["review_id","label_pakar2"]]
orig = p1.merge(p2, on="review_id")

# cek apakah v3 pakar masih asli
v3_vs_orig = v3.merge(orig, on="review_id", suffixes=("_v3","_asli"))
n_pakar1_beda = (v3_vs_orig["label_pakar1_v3"].str.capitalize() !=
                 v3_vs_orig["label_pakar1_asli"].str.capitalize()).sum()
n_pakar2_beda = (v3_vs_orig["label_pakar2_v3"].str.capitalize() !=
                 v3_vs_orig["label_pakar2_asli"].str.capitalize()).sum()
print(f"label_pakar1 di v3 berbeda dari pakar asli: {n_pakar1_beda}")
print(f"label_pakar2 di v3 berbeda dari pakar asli: {n_pakar2_beda}")

# tampilkan 5 contoh yang berubah
print("\nContoh 5 baris v2→v3 yang berubah:")
print(diff.head(5)[["review_id","text","label_konsensus_v2","label_konsensus_v3"]].to_string())