import os, re, time, warnings, unicodedata
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold, cross_validate
from sklearn.metrics import make_scorer, f1_score, recall_score
from sklearn.naive_bayes import MultinomialNB, ComplementNB
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC

warnings.filterwarnings("ignore")

# ============================================================
# KONFIGURASI
# ============================================================
TRAIN_FILE = "train_fixed.csv"
RANDOM     = 42
LABELS     = ["negatif", "netral", "positif"]

# Skema 5x5 (5 lipatan, diulang 5 kali)
N_SPLITS = 5
N_REPEAT = 5

# ============================================================
# PREPROCESSING (Sama persis dengan script sebelumnya)
# ============================================================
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
    s = re.sub(r"[\U0001F44D\U0001F44C\U0001F31F\u2B50\u2728\u2764\u2665\U0001F497\U0001F496\U0001F493\U0001F499\U0001FA77\U0001F929\U0001F60D\U0001F970\U0001FAF6\U0001F525\U0001F4AF]", " emopos ", s)
    s = re.sub(r"[\U0001F44E\U0001F621\U0001F92C]", " emoneg ", s)
    s = re.sub(r"[^a-z\s]", " ", s)
    s = re.sub(r"(.)\1{2,}", r"\1\1", s)
    return re.sub(r"\s+", " ", s).strip()

def kunci_grup(s):
    s = unicodedata.normalize("NFKC", str(s)).lower()
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9\s]", " ", re.sub(r"\\[rn]|<br>|[\r\n]+", " ", s))).strip()

# ============================================================
# LOAD DATA
# ============================================================
print("Memuat data...")
train = pd.read_csv(TRAIN_FILE)
train["y"] = train["label_final"].astype(str).str.lower().str.strip()
train = train[train["y"].isin(LABELS)]
if "ada_di_uji" in train: train = train[~train["ada_di_uji"].astype(str).str.lower().eq("true")]
if "perlu_cek" in train: train = train[train["perlu_cek"].isna()]

train["x"] = train["teks"].map(bersihkan)
train = train[train["x"] != ""]
train = train.reset_index(drop=True)

X, y = train["x"], train["y"]
grup = pd.Series(train["teks"].map(kunci_grup)).astype("category").cat.codes.values

print(f"Total data latih: {len(train)} | Distribusi: {y.value_counts().to_dict()}")

# ============================================================
# SKEMA VALIDASI 5x5 GROUP K-FOLD
# ============================================================
SPLITS = []
for r in range(N_REPEAT):
    SPLITS += list(StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM + r).split(X, y, groups=grup))
K = len(SPLITS)
print(f"Total lipatan validasi (5x5): {K}")

# ============================================================
# MODEL & FITUR
# ============================================================
word_tfidf = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_df=0.95, sublinear_tf=True, max_features=30000)
char_tfidf = TfidfVectorizer(analyzer='char_wb', ngram_range=(3, 5), min_df=3, sublinear_tf=True, max_features=30000)
tfidf_union = FeatureUnion([('word', word_tfidf), ('char', char_tfidf)])

custom_weights = {'negatif': 3.0, 'netral': 3.0, 'positif': 1.0}

MODELS = {
    "SVM": {
        "clf": SVC(class_weight=custom_weights, random_state=RANDOM),
        "params": [{"clf__kernel": ["linear"], "clf__C": [0.1, 1, 10]}]
    },
    "Logistic Regression": {
        "clf": LogisticRegression(max_iter=2000, class_weight=custom_weights, random_state=RANDOM),
        "params": {"clf__C": [0.1, 1, 10]},
    },
    "Random Forest": {
        "clf": RandomForestClassifier(class_weight=custom_weights, random_state=RANDOM, n_jobs=-1),
        "params": {"clf__n_estimators": [200], "clf__max_depth": [None, 50]},
    },
    "Naive Bayes": {
        "clf": MultinomialNB(),
        "params": {"clf__alpha": [0.1, 0.5, 1.0]},
    },
    "Complement NB": {
        "clf": ComplementNB(),
        "params": {"clf__alpha": [0.1, 0.5, 1.0]},
    }
}

# ============================================================
# EVALUASI DENGAN 5x5 CV
# ============================================================
# Tuning menggunakan Group K-Fold (3 lipatan) agar tidak bocor
TUNE_CV = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=RANDOM)
SCORING = {"f1_macro": "f1_macro"}

hasil_cv = []

for name, cfg in MODELS.items():
    print(f"\n=== Menjalankan 5x5 CV untuk {name} ===")
    pipe = Pipeline([("tfidf", tfidf_union), ("clf", cfg["clf"])])
    
    t0 = time.time()
    
    # 1. Cari hyperparameter terbaik (di dalam data latih menggunakan GroupKFold)
    # PERBAIKAN: Tambahkan groups=grup
    gs = GridSearchCV(pipe, cfg["params"], cv=TUNE_CV, scoring="f1_macro", n_jobs=1)
    gs.fit(X, y, groups=grup)
    best_est = gs.best_estimator_
    
    # 2. Evaluasi 5x5 Group CV dengan parameter terbaik
    cv_results = cross_validate(best_est, X, y, cv=SPLITS, scoring=SCORING, n_jobs=1, verbose=0)
    
    mean_f1 = np.mean(cv_results["test_f1_macro"])
    std_f1 = np.std(cv_results["test_f1_macro"])
    waktu = time.time() - t0
    
    print(f"Best Params : {gs.best_params_}")
    print(f"F1-Macro CV : {mean_f1:.4f} ± {std_f1:.4f} (Waktu: {waktu:.1f}s)")
    
    hasil_cv.append({
        "Model": name,
        "Best Params": str(gs.best_params_),
        "F1-Macro CV (5x5)": round(mean_f1, 4),
        "Std Dev": round(std_f1, 4)
    })

# ============================================================
# SIMPAN HASIL
# ============================================================
df_hasil = pd.DataFrame(hasil_cv).sort_values("F1-Macro CV (5x5)", ascending=False)
print("\n\n===== HASIL AKHIR (Table II yang Baru) =====")
print(df_hasil.to_string(index=False))
df_hasil.to_csv("hasil_unifikasi_table_ii.csv", index=False)
print("\n-> Tersimpan sebagai 'hasil_unifikasi_table_ii.csv'")