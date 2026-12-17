# sampling_ambigu_fixed.py
import numpy as np, pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_predict, StratifiedKFold
from sklearn.pipeline import make_pipeline, make_union
from sklearn.cluster import AgglomerativeClustering

# ========== 0. KONFIGURASI ==========
INPUT        = "test2_final_no_dup.csv"
KOLOM_TEXT   = "text"
KOLOM_LABEL  = "label"
KOLOM_RATING = "rating"
CONF_RENDAH  = 0.60   
JARAK_CLUSTER = 0.50  
SIZE_KONTROL = 10    
SEED = 42

KATA_KONTRAS = (r"\b(?:tapi|tp|namun|sayang|sayangnya|padahal|walaupun|meski|meskipun|"
                r"cuma|hanya|kurang|kecewa|lama|lambat|mahal|sempit|telat|jelek|buruk|"
                r"ribet|susah|sulit|antri|antrian)\b")

# ========== 1. LOAD & NORMALISASI ==========
df = pd.read_csv(INPUT)
df[KOLOM_TEXT] = df[KOLOM_TEXT].fillna("").astype(str)
# Pastikan label lowercase agar tidak bug di pencarian 'Netral'
df[KOLOM_LABEL] = df[KOLOM_LABEL].astype(str).str.lower().str.strip()

df = df[~df[KOLOM_TEXT].str.contains("UJI SISTEM", case=False)].reset_index(drop=True)
df["norm"] = (df[KOLOM_TEXT].str.lower()
              .str.replace(r"\\r\\n|\r|\n", " ", regex=True)
              .str.replace(r"[^a-z0-9\s]", " ", regex=True)
              .str.replace(r"\s+", " ", regex=True).str.strip())
df["n_words"] = df["norm"].str.split().str.len()

# ========== 2. UNCERTAINTY: probabilitas out-of-fold ==========
vec = make_union(
    TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True),
    TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2, sublinear_tf=True),
)
clf = make_pipeline(vec, LogisticRegression(max_iter=2000, class_weight="balanced", C=3))
proba = cross_val_predict(clf, df["norm"], df[KOLOM_LABEL],
                          cv=StratifiedKFold(5, shuffle=True, random_state=SEED),
                          method="predict_proba")
kelas = sorted(df[KOLOM_LABEL].unique())
df["oof_pred"] = [kelas[i] for i in proba.argmax(1)]
df["oof_conf"] = proba.max(1)
df["p_label"]  = [proba[i, kelas.index(l)] for i, l in enumerate(df[KOLOM_LABEL])]

# ========== 3. SINYAL AMBIGU ==========
r, l = df[KOLOM_RATING], df[KOLOM_LABEL]
df["s_netral"]   = l.eq("netral")  # <--- Fix lowercase
df["s_flag"]     = (df["perlu_cek"].notna() | df["perubahan"].notna()) if "perlu_cek" in df.columns else False
df["s_mismatch"] = ((r >= 4) & l.eq("negatif")) | ((r <= 2) & l.ne("negatif")) | \
                   ((r == 3) & l.ne("netral"))  | ((r >= 4) & l.eq("netral"))
df["s_disagree"] = df["oof_pred"].ne(l)
df["s_lowconf"]  = df["oof_conf"] < CONF_RENDAH
df["s_noinfo"]   = (df["n_words"] <= 2) & l.ne("positif")
df["s_kontras"]  = df["norm"].str.contains(KATA_KONTRAS) & l.ne("negatif")

df["skor"] = (3*df.s_flag + 3*df.s_mismatch + 2*df.s_netral + 2*df.s_disagree
              + 1*df.s_lowconf + 1*df.s_kontras + (1 - df.p_label))

kuat = df.s_flag | df.s_mismatch | df.s_netral | df.s_disagree | df.s_lowconf | df.s_noinfo
df["tier"] = np.where(kuat, "A_kuat", np.where(df.s_kontras, "B_lemah", "-"))
cand = df[df.tier != "-"].copy()

# ========== 4. DIVERSITY: 1 wakil per kelompok ulasan mirip ==========
tf = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), sublinear_tf=True).fit(df["norm"])
teks = cand["norm"].where(cand["norm"] != "", cand[KOLOM_TEXT])
X = tf.transform(teks).toarray()
X = np.hstack([X, np.full((len(X), 1), 1e-3)]) 
cl = AgglomerativeClustering(n_clusters=None, distance_threshold=JARAK_CLUSTER,
                             metric="cosine", linkage="average").fit(X)
cand["cluster"] = [f"{c}_{lb}" for c, lb in zip(cl.labels_, cand[KOLOM_LABEL])]
cand["cluster_size"] = cand.groupby("cluster")["cluster"].transform("size")

wakil = (cand.sort_values(["skor", "n_words"], ascending=False)
             .groupby("cluster").head(1).copy())

def alasan(x):
    a = []
    if x.s_netral:   a.append("label Netral")
    if x.s_flag:     a.append("ditandai perlu_cek")
    if x.s_mismatch: a.append("rating-label tidak cocok")
    if x.s_disagree: a.append(f"model beda ({x.oof_pred})")
    elif x.s_lowconf: a.append("model ragu")
    if x.s_kontras:  a.append("kata kontras/keluhan")
    if x.s_noinfo:   a.append("pendek tanpa opini")
    return "; ".join(a)
wakil["alasan_dipilih"] = wakil.apply(alasan, axis=1)
wakil["kelompok"] = "ambigu"

# ========== 5. KONTROL: sampel acak terstratifikasi ==========
jelas = df[df.tier == "-"]
porsi = SIZE_KONTROL / len(jelas) if len(jelas) > 0 else 0
kontrol = (jelas.groupby(KOLOM_LABEL, group_keys=False)
                .apply(lambda g: g.sample(max(1, round(len(g) * porsi)), random_state=SEED)).copy())
kontrol["alasan_dipilih"] = "kontrol acak (data jelas)"
kontrol["kelompok"] = "kontrol"

# ========== 6. GABUNG & EKSPOR (2 FILE TERPISAH) ==========
final = pd.concat([wakil, kontrol]).sample(frac=1, random_state=SEED).reset_index(drop=True)
final["no"] = np.arange(1, len(final) + 1)

# BERSIHKAN TEKS DARI TAG HTML/ENTER
final[KOLOM_TEXT] = final[KOLOM_TEXT].str.replace(r"\\r\\n", " ", regex=True).str.replace(r"<br>", " ", regex=True)

# File 1: Pakar 1
df_pakar1 = final[["no", KOLOM_TEXT]].copy()
df_pakar1["label_pakar_1"] = ""
df_pakar1.to_csv("Tugas_Anotasi_Pakar_1.csv", index=False, encoding="utf-8-sig")

# File 2: Pakar 2
df_pakar2 = final[["no", KOLOM_TEXT]].copy()
df_pakar2["label_pakar_2"] = ""
df_pakar2.to_csv("Tugas_Anotasi_Pakar_2.csv", index=False, encoding="utf-8-sig")

# File Internal: Untuk arsip Anda
final[["no", "review_id", KOLOM_RATING, KOLOM_TEXT, KOLOM_LABEL, "oof_pred", "oof_conf",
       "kelompok", "alasan_dipilih"]].to_csv("sampel_INTERNAL.csv", index=False)

print(f"Total data uji      : {len(df)}")
print(f"Sampel Ambigu (wakil): {len(wakil)}")
print(f"Sampel Kontrol      : {len(kontrol)}")
print(f"TOTAL DIKIRIM PAKAR : {len(final)}")
print(f"\n✅ File dibuat: 'Tugas_Anotasi_Pakar_1.csv' dan 'Tugas_Anotasi_Pakar_2.csv'")