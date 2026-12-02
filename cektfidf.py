import pandas as pd
import re
import unicodedata
from sklearn.feature_extraction.text import TfidfVectorizer

# ============================================================
# 1. FUNGSI BERSIHKAN (Disalin langsung dari bandingkan_model.py)
# ============================================================
EMO_POS = r"[👍👌🌟⭐✨❤♥💗💖💓💙🩷🤩😍🥰🫶🔥💯]"
EMO_NEG = r"[👎😡🤬]"

def bersihkan(s):
    s = unicodedata.normalize("NFKC", str(s)).lower()
    s = re.sub(r"\\[rn]|<br>", " ", s)
    s = re.sub(r"http\S+", " ", s)

    # Aturan negasi kustom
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
    s = re.sub(r"\s+", " ", s).strip()
    
    return s

# ============================================================
# 2. LOAD DATA & PILIH SAMPEL
# ============================================================
print("Memuat data latih...")
train = pd.read_csv("train_fixed.csv")

# KITA CARI 2 ULASAN YANG MENGANDUNG KATA "LAMBAT" DAN "RAMAH"
# Agar tabelnya nanti merepresentasikan bobot yang berbeda
ulasan_1 = train[train['teks'].str.contains('lambat', case=False, na=False)].iloc[0]
ulasan_2 = train[train['teks'].str.contains('ramah', case=False, na=False)].iloc[0]

sampel = pd.DataFrame([ulasan_1, ulasan_2])

print("\n=== DUA ULASAN SAMPEL (RIIL DARI DATASET) ===")
for i, row in sampel.iterrows():
    print(f"Ulasan {i+1}: {row['teks'][:120]}...")

# ============================================================
# 3. FIT TF-IDF (MENGGUNAKAN SELURUH DATA LATIH)
# ============================================================
print("\nMenghitung TF-IDF...")
# Parameter harus SAMA PERSIS dengan yang dipakai di bandingkan_model.py
tfidf = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_df=0.95, 
                        sublinear_tf=True, max_features=20000)

# Fit pada seluruh teks latih (yang sudah dibersihkan)
teks_latih_bersih = train['teks'].fillna('').apply(bersihkan)
tfidf.fit(teks_latih_bersih)

# Transform dua sampel ulasan
teks_sampel_bersih = sampel['teks'].fillna('').apply(bersihkan)
X_sampel = tfidf.transform(teks_sampel_bersih)

# ============================================================
# 4. AMBIL BOBOT UNTUK KATA KUNCI DI TABEL
# ============================================================
kata_kunci = ['pelayanan', 'lambat', 'ramah', 'dokter']
vocab = tfidf.get_feature_names_out()
kata_ada = {k: i for i, k in enumerate(vocab) if k in kata_kunci}

print("\n=== HASIL BOBOT TF-IDF RIIL ===")
print(f"{'Istilah':<15} {'Bobot Ulasan 1':<18} {'Bobot Ulasan 2':<18}")
print("-" * 50)
for kata, idx in kata_ada.items():
    b1 = X_sampel[0, idx]
    b2 = X_sampel[1, idx]
    print(f"{kata:<15} {b1:<18.4f} {b2:<18.4f}")

print("\nCatatan:")
print("Jika bobot 0.0000, berarti kata tersebut tidak ada di dalam ulasan sampel tersebut.")