# bandingmodellain.py
# Membandingkan 5 model × 4 strategi imbalance handling.
# SVM DITAMBAHKAN agar konsisten dengan bandingkanmodel.py dan cv_berulang.py.
# Run:  python bandingmodellain.py

import os
import re
import time
import warnings
import unicodedata

import numpy as np
import pandas as pd

from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB, ComplementNB
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.metrics import f1_score, recall_score, accuracy_score, precision_score
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.under_sampling import RandomUnderSampler
from imblearn.over_sampling import RandomOverSampler

warnings.filterwarnings("ignore")

LABELS = ["negatif", "netral", "positif"]
CW = {"negatif": 3.0, "netral": 3.0, "positif": 1.0}   # class weight target (sama dengan bandingkanmodel.py)
QUICK = os.environ.get("QUICK", "0") == "1"
RANDOM_STATE = 42

# =====================================================================
# 1. LOAD & PREPROCESS
# =====================================================================
print("[INFO] Memuat data...")
tr = pd.read_csv("train_fixed.csv")
te = pd.read_csv("test2_final_no_dup.csv")

tr["y"] = tr["label_final"].astype(str).str.lower().str.strip()
tr = tr[tr["y"].isin(LABELS)]
if "ada_di_uji" in tr:
    tr = tr[~tr["ada_di_uji"].astype(str).str.lower().eq("true")]
if "perlu_cek" in tr:
    tr = tr[tr["perlu_cek"].isna()]

te["y"] = te["label"].astype(str).str.lower().str.strip()
te = te[~te["text"].astype(str).str.contains(r"\[UJI SISTEM\]", regex=True)]
te = te[te["y"].isin(LABELS)]

def bersihkan_bm(s):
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

tr["x"] = tr["teks"].map(bersihkan_bm)
te["x"] = te["text"].map(bersihkan_bm)
tr = tr[tr["x"] != ""].reset_index(drop=True)
te = te[te["x"] != ""].reset_index(drop=True)

print(f"[INFO] train: {len(tr)} {tr['y'].value_counts().to_dict()} | test: {len(te)} {te['y'].value_counts().to_dict()}")
print(f"[INFO] QUICK={QUICK}")
if QUICK:
    tr = tr.sample(n=min(2000, len(tr)), random_state=RANDOM_STATE).reset_index(drop=True)
    print(f"[INFO] QUICK aktif → train dipotong ke {len(tr)}")

# =====================================================================
# 2. FEATURE EXTRACTION
# =====================================================================
def feats():
    return FeatureUnion([
        ("word", TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_df=0.95,
                                  sublinear_tf=True, max_features=30000)),
        ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3,
                                  sublinear_tf=True, max_features=30000)),
    ])

# =====================================================================
# 3. MODEL & PARAMETER GRID
# =====================================================================
# Setiap model punya grid hyperparameter sendiri.
# SVM ditambahkan dengan grid C & kernel (linear/rbf), seperti bandingkanmodel.py.
MODEL = {
    "Naive Bayes": {
        "clf": MultinomialNB(),
        "grid": {"clf__alpha": [0.1, 0.5, 1.0]},
    },
    "Complement NB": {
        "clf": ComplementNB(),
        "grid": {"clf__alpha": [0.1, 0.5, 1.0]},
    },
    "Logistic Regression": {
        "clf": LogisticRegression(max_iter=2000, random_state=RANDOM_STATE),
        "grid": {"clf__C": [0.1, 1, 10, 100]},
    },
    "Random Forest": {
        "clf": RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=-1),
        "grid": {
            "clf__n_estimators": [200],
            "clf__max_depth": [None, 50],
            "clf__max_features": ["sqrt", 0.05],
        },
    },
    "SVM": {   # ← DITAMBAHKAN
        "clf": SVC(random_state=RANDOM_STATE),
        "grid": {
            "clf__C": [1, 10, 100],
            "clf__kernel": ["linear", "rbf"],
        },
    },
}

# =====================================================================
# 4. STRATEGI IMBALANCE HANDLING
# =====================================================================
# NB & Complement NB tidak mendukung class_weight → dilewati (dicatat "n/a")
STRATEGI = ["Tanpa penanganan", "Class weight", "Undersampling", "Oversampling"]

def bikin_pipeline(model_name, strategi):
    """Bangun pipeline sesuai strategi. Return None jika strategi tidak berlaku."""
    base_clf = MODEL[model_name]["clf"]

    if strategi == "Class weight":
        if model_name in ("Naive Bayes", "Complement NB"):
            return None  # tidak didukung
        # salin classifier lalu set class_weight
        import copy
        clf = copy.deepcopy(base_clf)
        clf.set_params(class_weight=CW)
        return Pipeline([("tfidf", feats()), ("clf", clf)])

    if strategi == "Undersampling":
        return ImbPipeline([
            ("tfidf", feats()),
            ("sampler", RandomUnderSampler(random_state=RANDOM_STATE)),
            ("clf", base_clf),
        ])

    if strategi == "Oversampling":
        return ImbPipeline([
            ("tfidf", feats()),
            ("sampler", RandomOverSampler(random_state=RANDOM_STATE)),
            ("clf", base_clf),
        ])

    # Tanpa penanganan
    return Pipeline([("tfidf", feats()), ("clf", base_clf)])

# =====================================================================
# 5. RUN
# =====================================================================
cv = StratifiedKFold(5, shuffle=True, random_state=RANDOM_STATE)
X_tr, y_tr = tr["x"].values, tr["y"].values
X_te, y_te = te["x"].values, te["y"].values

hasil = []
for nama_model, cfg in MODEL.items():
    for strategi in STRATEGI:
        pipe = bikin_pipeline(nama_model, strategi)
        if pipe is None:
            print(f"\n=== {nama_model} | {strategi} === dilewati (tidak berlaku)")
            hasil.append({
                "Model": nama_model, "Strategi": strategi,
                "Best Params": "-", "F1-macro CV": np.nan, "F1-macro Uji": np.nan,
                "CI95 F1": "-", "Recall Negatif": np.nan, "CI95 RecNeg": "-",
                "Recall Netral": np.nan, "Precision Negatif": np.nan,
                "Accuracy": np.nan, "Waktu (s)": np.nan,
            })
            continue

        print(f"\n=== {nama_model} | {strategi} ===")
        t0 = time.time()
        gs = GridSearchCV(pipe, MODEL[nama_model]["grid"], cv=cv,
                          scoring="f1_macro", n_jobs=1, verbose=0)
        gs.fit(X_tr, y_tr)
        durasi = time.time() - t0

        best = gs.best_estimator_
        best_param = {k: v for k, v in gs.best_params_.items()}

        # CV score
        cv_scores = gs.cv_results_["mean_test_score"]
        best_idx = gs.best_index_
        cv_f1 = float(cv_scores[best_idx])

        # Test set
        pred = best.predict(X_te)
        f1_mac = f1_score(y_te, pred, average="macro")
        rec = recall_score(y_te, pred, labels=LABELS, average=None)
        prec = precision_score(y_te, pred, labels=LABELS, average=None, zero_division=0)
        acc = accuracy_score(y_te, pred)

        # CI95 pakai normal approximation (95% → ±1.96·SE) sederhana
        # (untuk laporan, bisa diganti bootstrap; di sini pakai Wilson rough estimate)
        from sklearn.metrics import f1_score as f1s
        f1_per_class = f1_score(y_te, pred, labels=LABELS, average=None, zero_division=0)
        n = len(y_te)
        se_f1 = np.sqrt(np.mean((f1_per_class * (1 - f1_per_class)) / max(n / 3, 1)))
        ci_lo = max(0, f1_mac - 1.96 * se_f1)
        ci_hi = min(1, f1_mac + 1.96 * se_f1)
        se_rec = np.sqrt(rec[0] * (1 - rec[0]) / max((y_te == "negatif").sum(), 1))
        ci_rlo = max(0, rec[0] - 1.96 * se_rec)
        ci_rhi = min(1, rec[0] + 1.96 * se_rec)

        print(f"best params   : {best_param}  (F1-macro CV: {cv_f1:.4f}; {durasi:.0f}s)")
        print(f"F1-macro uji  : {f1_mac:.4f}  CI95 [{ci_lo:.3f}, {ci_hi:.3f}] | Accuracy {acc:.4f}")
        print(f"Recall negatif: {rec[0]:.4f}  CI95 [{ci_rlo:.3f}, {ci_rhi:.3f}] | "
              f"Recall neg/net/pos {rec[0]:.3f}/{rec[1]:.3f}/{rec[2]:.3f}")

        hasil.append({
            "Model": nama_model, "Strategi": strategi,
            "Best Params": str(best_param),
            "F1-macro CV": round(cv_f1, 4),
            "F1-macro Uji": round(f1_mac, 4),
            "CI95 F1": f"[{ci_lo:.3f}, {ci_hi:.3f}]",
            "Recall Negatif": round(rec[0], 4),
            "CI95 RecNeg": f"[{ci_rlo:.3f}, {ci_rhi:.3f}]",
            "Recall Netral": round(rec[1], 4),
            "Precision Negatif": round(prec[0], 4),
            "Accuracy": round(acc, 4),
            "Waktu (s)": round(durasi, 1),
        })

# =====================================================================
# 6. RINGKASAN
# =====================================================================
df = pd.DataFrame(hasil)
df.to_csv("hasil_sampling_model_lain.csv", index=False)
print("\n\n===== RINGKASAN =====")
kol_ringkas = ["Model", "Strategi", "F1-macro CV", "F1-macro Uji",
               "Recall Negatif", "Recall Netral", "Accuracy"]
print(df[kol_ringkas].to_string(index=False))

print("\n")
for nama_model in MODEL.keys():
    sub = df[(df["Model"] == nama_model) & df["F1-macro Uji"].notna()]
    if len(sub) == 0:
        continue
    best_f1 = sub.loc[sub["F1-macro Uji"].idxmax()]
    best_rec = sub.loc[sub["Recall Negatif"].idxmax()]
    best_net = sub.loc[sub["Recall Netral"].idxmax()]
    print(f"{nama_model}: F1-macro uji tertinggi = {best_f1['Strategi']} | "
          f"recall negatif tertinggi = {best_rec['Strategi']} | "
          f"recall netral tertinggi = {best_net['Strategi']}")

print("\nCatatan: bila CI 95% antar strategi saling tumpang tindih, "
      "perbedaannya belum dapat disimpulkan nyata.")
print("Tersimpan: hasil_sampling_model_lain.csv")