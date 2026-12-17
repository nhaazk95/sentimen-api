"""
lihat_salah.py — tampilkan ulasan yang diprediksi salah oleh model SVM.
Pakai model_terbaik1.pkl (pipeline SVC — step name bisa 'clf' atau 'svm').
"""
import re, unicodedata
import joblib
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

# ---------- preprocessing (sama dengan fullujimodel.py) ----------
EMO_POS = r"[👍👌🌟⭐✨❤♥💗💖💓💙🩷🤩😍🥰🫶🔥💯]"
EMO_NEG = r"[👎😡🤬]"

def bersihkan(s):
    s = unicodedata.normalize("NFKC", str(s)).lower()
    s = re.sub(r"\\[rn]|<br>", " ", s)
    s = re.sub(r"http\S+", " ", s)
    s = re.sub(r"\b(?:tidak|ga|gak|nggak|ngga|tdk|tak)\s+(?:kelamaan|lama)\b", " cepat ", s)
    s = re.sub(r"\b(?:tidak|ga|gak|nggak|ngga|tdk|tak)\s+(?:lambat|lelet)\b", " cepat ", s)
    s = re.sub(r"\b(?:tidak|ga|gak|nggak|ngga|tdk|tak)\s+(?:siang)\b", " pagi ", s)
    s = re.sub(r"\b(?:tidak|ga|gak|nggak|ngga|tdk|tak)\s+(?:membedabedakan)\b", " adil ", s)
    s = re.sub(r"\b(?:tidak|ga|gak|nggak|ngga|tdk|tak)\s+(?:ada\s+)?(?:kekurangan|kurangnya|kurang|masalah)\b", " sempurna ", s)
    s = re.sub(r"\b(?:tidak|ga|gak|nggak|ngga|tdk|tak)\s+(?:jauh|lama|lelet|mahal|ribet|kecewa|mengecewakan)\b", " bagus ", s)
    s = re.sub(r"\b(?:tidak|ga|gak|nggak|ngga|tdk|tak)\s+(?:usah|perlu)\s+bawa\b", " bagus ", s)
    s = re.sub(r"\b(?:tidak|ga|gak|nggak|ngga|tdk|tak)\s+bakal\s+lupain?\b", " suka ", s)
    s = re.sub(r"\b(?:memeuaskann|memeuaskan|muas|muaskn|memuaskan)\b", " puas ", s)
    s = re.sub(r"\b(?:bgs|bgus|bagus|mantap|mantul|keren)\b", " bagus ", s)
    s = re.sub(EMO_POS, " emopos ", s)
    s = re.sub(EMO_NEG, " emoneg ", s)
    s = re.sub(r"[^a-z\s]", " ", s)
    s = str(s).lower()
    s = re.sub(r"(.)\1{2,}", r"\1\1", s)
    s = re.sub(r"[^\w\s]", " ", s)
    return re.sub(r"\s+", " ", s).strip()

# ---------- load model ----------
print("Memuat model...")
model = joblib.load("model_terbaik1.pkl")
# handle 2 format: pipeline langsung (fullujimodel.py) atau dict/list (ops_agent)
if isinstance(model, dict) and "pipeline" in model:
    pipe = model["pipeline"]
    le   = model.get("label_encoder")
elif isinstance(model, (list, tuple)) and len(model) == 2:
    pipe = Pipeline([("tfidf", model[0]), ("clf", model[1])])
    le   = None
else:
    pipe, le = model, None
print("Pipeline steps:", [s[0] for s in pipe.steps])

# ---------- load test ground truth ----------
te = pd.read_csv("test_ground_truth_konsensus_v3.csv")
lab_col = "label_konsensus" if "label_konsensus" in te.columns else "label"
te = te[te[lab_col].astype(str).str.lower().str.strip().isin(["negatif","netral","positif"])]
te = te[~te["text"].astype(str).str.contains(r"\[UJI SISTEM\]", regex=True)].reset_index(drop=True)

te["x"] = te["text"].map(bersihkan)
te["y_true"] = te[lab_col].astype(str).str.strip().str.capitalize()

print(f"Menguji {len(te)} ulasan...")
pred = pipe.predict(te["x"].values)
if hasattr(pred[0], "item"):
    pred = [p.item() if hasattr(p, "item") else p for p in pred]
if le is not None:
    try:
        pred = le.inverse_transform(pred)
    except Exception:
        pass
te["y_pred"] = pd.Series(pred).astype(str).str.strip().str.capitalize()

# ---------- confusion matrix (pakai pandas crosstab) ----------
print("\n=== CONFUSION MATRIX (baris = pakar, kolom = prediksi SVM) ===")
cm = pd.crosstab(te["y_true"], te["y_pred"], margins=True, margins_name="Total")
print(cm.to_string())

# ---------- salah prediksi ----------
salah = te[te["y_true"] != te["y_pred"]].copy()
print(f"\nTotal salah: {len(salah)} / {len(te)} = {100*len(salah)/len(te):.2f}%")

print("\n=== Distribusi arah kesalahan ===")
arah = salah.groupby(["y_true", "y_pred"]).size().reset_index(name="jumlah")
arah = arah.sort_values("jumlah", ascending=False)
arah["persen"] = (100 * arah["jumlah"] / len(salah)).round(1)
print(arah.to_string(index=False))

# simpan untuk Excel
arah.to_csv("ringkasan_arah_kesalahan.csv", index=False, encoding="utf-8-sig")

# ---------- kategori "parah": pakar Negatif tapi diprediksi Positif, dst. ----------
print("\n" + "="*80)
print("KATEGORI SERIUS (berlawanan kutub):")
print("="*80)

kategori = [
    ("Negatif → Positif",  "Negatif", "Positif"),
    ("Positif → Negatif",  "Positif", "Negatif"),
    ("Negatif → Netral",   "Negatif", "Netral"),
    ("Netral  → Negatif",  "Netral",  "Negatif"),
    ("Netral  → Positif",  "Netral",  "Positif"),
    ("Positif → Netral",   "Positif", "Netral"),
]

for nama, yt, yp in kategori:
    sub = salah[(salah["y_true"] == yt) & (salah["y_pred"] == yp)]
    if len(sub) == 0:
        continue
    print(f"\n--- {nama} : {len(sub)} baris ---")
    cols = [c for c in ["review_id","rs_name","rating","text","y_true","y_pred"] if c in sub.columns]
    for i, (_, r) in enumerate(sub.head(15).iterrows(), 1):
        teks = str(r["text"]).replace("\n", " ")[:140]
        print(f"  {i:2d}. [{r.get('rating','-')}] {teks}")
    if len(sub) > 15:
        print(f"  ... ({len(sub)-15} lainnya, lihat file CSV)")

# ---------- simpan semua salah prediksi ----------
cols_out = [c for c in ["review_id","rs_name","rating","text","clean",
                        "y_true","y_pred","sumber_label","label_pakar1",
                        "label_pakar2","label_dataset","label_konsensus"]
            if c in salah.columns]
salah[cols_out].sort_values(["y_true","y_pred"]).to_csv(
    "prediksi_salah_svm.csv", index=False, encoding="utf-8-sig")
print(f"\n[OK] Semua {len(salah)} ulasan salah → prediksi_salah_svm.csv")
print("[OK] Ringkasan arah kesalahan → ringkasan_arah_kesalahan.csv")

# ---------- distribusi probabilitas/margin untuk yang salah ----------
try:
    clf_step = pipe.steps[-1][1]
    tfidf_step = pipe.steps[0][1]
    X = tfidf_step.transform(te["x"].values)
    S = clf_step.decision_function(X)
    if S.ndim > 1:
        P = np.sort(S, axis=1)
        margin = P[:,-1] - P[:,-2]
        te["margin"] = margin
    else:
        te["margin"] = np.abs(S)
    salah_m = te[te["y_true"] != te["y_pred"]].copy()
    print("\n=== Margin keputusan untuk ulasan yang salah ===")
    print(f"  rata-rata margin salah: {salah_m['margin'].mean():.3f}")
    print(f"  median  margin salah  : {salah_m['margin'].median():.3f}")
    print(f"  (margin kecil = model ragu-ragu)")
    salah_m[["review_id","y_true","y_pred","margin","text"]].sort_values("margin").head(20).to_csv(
        "prediksi_salah_margin_kecil.csv", index=False, encoding="utf-8-sig")
    print("  [OK] 20 margin terkecil → prediksi_salah_margin_kecil.csv")
except Exception as e:
    print(f"[skip] tidak bisa hitung margin: {e}")