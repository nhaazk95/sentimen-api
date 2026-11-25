# bandingmodellain.py — 5 model × 4 strategi, ~10 menit
import os, re, time, warnings, unicodedata, copy
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.naive_bayes import MultinomialNB, ComplementNB
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.metrics import f1_score, recall_score, precision_score, accuracy_score
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.under_sampling import RandomUnderSampler
from imblearn.over_sampling import RandomOverSampler
warnings.filterwarnings("ignore")

# ============================================================
# KONFIGURASI
# ============================================================
TRAIN_FILE, TEST_FILE = "train_fixed.csv", "test2_final_no_dup.csv"
LABELS = ["negatif", "netral", "positif"]
CW = {"negatif": 3.0, "netral": 3.0, "positif": 1.0}
RANDOM_STATE = 42
QUICK = os.environ.get("QUICK") == "1"

print("[INFO] Memuat data...")
tr = pd.read_csv(TRAIN_FILE)
te = pd.read_csv(TEST_FILE)

tr["y"] = tr["label_final"].astype(str).str.lower().str.strip()
tr = tr[tr["y"].isin(LABELS)]
if "ada_di_uji" in tr:
    tr = tr[~tr["ada_di_uji"].astype(str).str.lower().eq("true")]
if "perlu_cek" in tr:
    tr = tr[tr["perlu_cek"].isna()]

te["y"] = te["label"].astype(str).str.lower().str.strip()
te = te[~te["text"].astype(str).str.contains(r"\[UJI SISTEM\]", regex=True)]
te = te[te["y"].isin(LABELS)]

# ============================================================
# PEMBERSIHAN (SAMA DENGAN bandingkan_model.py)
# ============================================================
EMO_POS = r"[👍👌🌟⭐✨❤♥💗💖💓💙🩷🤩😍🥰🫶🔥💯]"
EMO_NEG = r"[👎😡🤬]"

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
    s = re.sub(EMO_POS, " emopos ", s)
    s = re.sub(EMO_NEG, " emoneg ", s)
    s = re.sub(r"[^a-z\s]", " ", s)
    s = re.sub(r"(.)\1{2,}", r"\1\1", s)
    return re.sub(r"\s+", " ", s).strip()

tr["x"] = tr["teks"].map(bersihkan_bm)
te["x"] = te["text"].map(bersihkan_bm)
tr = tr[tr["x"] != ""].reset_index(drop=True)
te = te[te["x"] != ""].reset_index(drop=True)

print(f"[INFO] train: {len(tr)} {tr['y'].value_counts().to_dict()} | test: {len(te)} {te['y'].value_counts().to_dict()}")
if QUICK:
    tr = tr.sample(n=min(2000, len(tr)), random_state=RANDOM_STATE).reset_index(drop=True)

# ============================================================
# TF-IDF WORD-ONLY (cepat: ~3-4x lebih ringan dari word+char)
# ============================================================
def feats():
    return TfidfVectorizer(
        ngram_range=(1, 2), min_df=2, max_df=0.95,
        sublinear_tf=True, max_features=20000,
    )

# ============================================================
# MODEL & GRID (5 model)
# ============================================================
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
        "grid": {"clf__C": [0.1, 1, 10]},
    },
    "Random Forest": {
        "clf": RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=-1),
        "grid": {"clf__n_estimators": [200], "clf__max_depth": [None, 50]},
    },
    "SVM": {
        "clf": SVC(random_state=RANDOM_STATE),
        "grid": [
            {"clf__kernel": ["linear"], "clf__C": [0.1, 1, 10]},
        ],
    },
}

# ============================================================
# STRATEGI
# ============================================================
STRATEGI = ["Tanpa penanganan", "Class weight", "Undersampling", "Oversampling"]
PRIOR_CW = np.array([3.0, 3.0, 1.0])
PRIOR_CW = PRIOR_CW / PRIOR_CW.sum()

def bikin_pipeline(model_name, strategi):
    base_clf = MODEL[model_name]["clf"]
    if strategi == "Class weight":
        if model_name in ("Naive Bayes", "Complement NB"):
            clf = copy.deepcopy(base_clf)
            clf.set_params(class_prior=PRIOR_CW)
            return Pipeline([("tfidf", feats()), ("clf", clf)])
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
    return Pipeline([("tfidf", feats()), ("clf", base_clf)])

# ============================================================
# RUN (5 model × 4 strategi = 20 kombinasi)
# ============================================================
cv = StratifiedKFold(5, shuffle=True, random_state=RANDOM_STATE)
X_tr, y_tr = tr["x"].values, tr["y"].values
X_te, y_te = te["x"].values, te["y"].values

hasil = []
for nama_model, cfg in MODEL.items():
    for strategi in STRATEGI:
        pipe = bikin_pipeline(nama_model, strategi)
        print(f"\n=== {nama_model} | {strategi} ===")

        t0 = time.time()
        gs = GridSearchCV(pipe, MODEL[nama_model]["grid"], cv=cv,
                          scoring="f1_macro", n_jobs=-1, verbose=0)
        gs.fit(X_tr, y_tr)
        durasi = time.time() - t0

        best = gs.best_estimator_
        pred = best.predict(X_te)
        f1_mac = f1_score(y_te, pred, average="macro")
        rec = recall_score(y_te, pred, labels=LABELS, average=None)
        prec = precision_score(y_te, pred, labels=LABELS, average=None, zero_division=0)
        acc = accuracy_score(y_te, pred)

        print(f"best params   : {gs.best_params_}  (F1-macro CV: {gs.best_score_:.4f}; {durasi:.0f}s)")
        print(f"F1-macro uji  : {f1_mac:.4f} | Accuracy {acc:.4f}")
        print(f"Recall neg/net/pos: {rec[0]:.3f}/{rec[1]:.3f}/{rec[2]:.3f}")

        hasil.append({
            "Model": nama_model, "Strategi": strategi,
            "Best Params": str(gs.best_params_),
            "F1-macro CV": round(gs.best_score_, 4),
            "F1-macro Uji": round(f1_mac, 4),
            "Recall Negatif": round(rec[0], 4),
            "Recall Netral": round(rec[1], 4),
            "Precision Negatif": round(prec[0], 4),
            "Accuracy": round(acc, 4),
            "Waktu (s)": round(durasi, 1),
        })

# ============================================================
# RINGKASAN
# ============================================================
df = pd.DataFrame(hasil)
df.to_csv("hasil_sampling_model_lain.csv", index=False)
print("\n\n===== RINGKASAN =====")
kol = ["Model", "Strategi", "F1-macro CV", "F1-macro Uji",
       "Recall Negatif", "Recall Netral", "Accuracy"]
print(df[kol].to_string(index=False))

print("\n")
for nama_model in MODEL.keys():
    sub = df[(df["Model"] == nama_model) & df["F1-macro Uji"].notna()]
    if len(sub) == 0:
        continue
    bf1 = sub.loc[sub["F1-macro Uji"].idxmax()]
    bnt = sub.loc[sub["Recall Netral"].idxmax()]
    print(f"{nama_model}: F1-macro tertinggi = {bf1['Strategi']} | "
          f"recall netral tertinggi = {bnt['Strategi']}")

print("\nTersimpan: hasil_sampling_model_lain.csv")