import re, unicodedata
import joblib
import pandas as pd
from sklearn.pipeline import Pipeline

# ---------- preprocessing (sama dengan model_baru.py) ----------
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
    s = re.sub(r"(.)\1{2,}", r"\1\1", s)
    return re.sub(r"\s+", " ", s).strip()

# ---------- load model ----------
obj = joblib.load("model_terbaik1.pkl")
if hasattr(obj, "predict"):
    pipe = obj
elif isinstance(obj, (list, tuple)):
    pipe = Pipeline([("tfidf", obj[0]), ("clf", obj[1])])
elif isinstance(obj, dict):
    pipe = obj.get("pipeline") or obj
else:
    raise RuntimeError("Struktur model tidak dikenali")

# ---------- load data konsensus ----------
df = pd.read_csv("test_ground_truth_konsensus.csv")

# normalisasi label
df["y_pakar"] = df["label_konsensus"].astype(str).str.strip().str.capitalize()

# preprocessing teks
df["x"] = df["text"].map(bersihkan)

# prediksi SVM
pred = pipe.predict(df["x"].values)
df["y_svm"] = pd.Series(pred).astype(str).str.strip().str.capitalize()

# ---------- cek perbedaan ----------
beda = df[df["y_pakar"] != df["y_svm"]].copy()
sama  = df[df["y_pakar"] == df["y_svm"]]

print("Total data uji        :", len(df))
print("Sama (pakar == SVM)   :", len(sama))
print("Berbeda (pakar != SVM):", len(beda))
print("Persentase beda       :", round(100 * len(beda) / len(df), 2), "%")

print("\nSebaran arah perbedaan:")
print(beda.groupby(["y_pakar", "y_svm"]).size().reset_index(name="jumlah").to_string(index=False))

# urutkan berdasarkan pasangan label
beda = beda.sort_values(["y_pakar", "y_svm", "review_id"])

# kolom yang ditampilkan
kolom = ["review_id", "rs_name", "rating", "text", "label_konsensus", "y_svm"]
kolom = [c for c in kolom if c in beda.columns]
kolom += ["status_konsensus"] if "status_konsensus" in beda.columns else []

print("\nContoh 20 data berbeda:")
print(beda[kolom].head(20).to_string(index=False))

# simpan semua perbedaan
beda[kolom].to_csv("perbedaan_pakar_vs_svm.csv", index=False, encoding="utf-8-sig")
print("\n[OK] Semua perbedaan disimpan ke: perbedaan_pakar_vs_svm.csv")