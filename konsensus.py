import pandas as pd
from sklearn.metrics import cohen_kappa_score

# ---------- 1) Baca sheet Anotasi ----------
anot = pd.read_excel("Validasi Data Pakar 1 & 2.xlsx", sheet_name="Anotasi")
anot = anot.iloc[:, [0, 1, 2, 5, 7]].copy()          # No, text, label_awal, Pakar1, Pakar2
anot.columns = ["no", "text", "label_awal", "pakar1", "pakar2"]
anot = anot.dropna(subset=["no"]).reset_index(drop=True)
for c in ["text", "label_awal", "pakar1", "pakar2"]:
    anot[c] = anot[c].astype(str).str.strip()

# ---------- 2) Baca CSV untuk resolusi 3 ulasan tidak sepakat ----------
csv = pd.read_csv("test_ground_truth_konsensus_v3.csv", encoding="utf-8-sig")
csv["text"] = csv["text"].astype(str).str.strip()

# ---------- 3) Bangun "data uji" = KONSENSUS 2 pakar ----------
def get_data_uji(row):
    if row["pakar1"] == row["pakar2"]:
        return row["pakar1"]                       # 103 ulasan sepakat
    hit = csv.loc[csv["text"] == row["text"], "label_konsensus"]   # 3 ulasan tidak sepakat
    return hit.iloc[0] if len(hit) else None

anot["data_uji"] = anot.apply(get_data_uji, axis=1)

# ---------- 4) Kappa antar-pakar (blind, 106 ulasan) — TIDAK BERUBAH ----------
k_p1p2 = cohen_kappa_score(anot.pakar1, anot.pakar2)
agree  = anot.pakar1 == anot.pakar2
print(f"Kappa Pakar1 vs Pakar2 (n=106) = {k_p1p2:.4f}")
print(f"Sepakat = {agree.sum()}/106 ; Tidak sepakat = {(~agree).sum()}")
print("No. ulasan tidak sepakat :", anot.loc[~agree, "no"].astype(int).tolist())

# ---------- 5) Tampilkan resolusi 3 ulasan tidak sepakat ----------
print("\nResolusi (data uji) untuk 3 ulasan tidak sepakat:")
print(anot.loc[~agree, ["no", "pakar1", "pakar2", "data_uji"]].to_string(index=False))

# ---------- 6) Perbedaan Pakar vs Data Uji (konsensus) ----------
d1 = anot[anot.pakar1 != anot.data_uji]
d2 = anot[anot.pakar2 != anot.data_uji]
print("\nPakar1 ≠ Data uji :", d1["no"].astype(int).tolist())
print("Pakar2 ≠ Data uji :", d2["no"].astype(int).tolist())
print(f"Jumlah beda Pakar1 vs Data uji : {len(d1)}")
print(f"Jumlah beda Pakar2 vs Data uji : {len(d2)}")

# ---------- 7) Kappa Pakar vs Data uji ----------
print(f"\nKappa Pakar1 vs Data uji = {cohen_kappa_score(anot.pakar1, anot.data_uji):.4f}")
print(f"Kappa Pakar2 vs Data uji = {cohen_kappa_score(anot.pakar2, anot.data_uji):.4f}")