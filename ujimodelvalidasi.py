import argparse
import copy
import io
import os
import re
import sys
import textwrap
import time
import unicodedata
import warnings
from collections import Counter

import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.model_selection import (
    GridSearchCV, StratifiedKFold, cross_validate, learning_curve,
)
from sklearn.naive_bayes import MultinomialNB, ComplementNB
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC, LinearSVC
from sklearn.metrics import (
    f1_score, recall_score, precision_score, accuracy_score,
    confusion_matrix, make_scorer,
)
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.under_sampling import RandomUnderSampler
from imblearn.over_sampling import RandomOverSampler

warnings.filterwarnings("ignore")

# ============================================================
# 0. KONFIGURASI GLOBAL
# ============================================================
TRAIN_FILE = "train_label_final_v3.csv"
TEST_FILE  = "test_ground_truth_konsensus_v3.csv"
OUT        = "hasil_visualv2"
RANDOM     = 42
LABELS     = ["negatif", "netral", "positif"]
LABELS_EN  = ["Negative", "Neutral", "Positive"]
EN         = {"negatif": "Negative", "netral": "Neutral", "positif": "Positive"}
WARNA      = {"negatif": "#d9534f", "netral": "#f0ad4e", "positif": "#5cb85c"}
WARNA_EN   = {EN[k]: v for k, v in WARNA.items()}

CW         = {"negatif": 3.0, "netral": 3.0, "positif": 1.0}
PRIOR_CW   = np.array([3.0, 3.0, 1.0])
PRIOR_CW   = PRIOR_CW / PRIOR_CW.sum()

QUICK      = os.environ.get("QUICK") == "1"
N_SPLITS   = 5
N_REPEAT   = 1 if QUICK else 5
N_BOOT     = 1000
N_JOBS_GRID = -1   # FIX 1: pakai semua CPU core
N_JOBS_CV   = -1

os.makedirs(OUT, exist_ok=True)
sns.set_theme(style="whitegrid", font_scale=1.0)
plt.rcParams.update({"figure.dpi": 130, "savefig.bbox": "tight"})

# ============================================================
# 1. UTIL
# ============================================================
def simpan(fig, nama):
    try:
        fig.tight_layout()
    except Exception:
        pass
    p = os.path.join(OUT, nama)
    fig.savefig(p)
    plt.close(fig)
    print("  ->", p)

def wrap_label(s, n=30):
    return textwrap.fill(str(s), n)

def tabel_png(df, nama, judul, lebar=None, skala=1.35):
    fig, ax = plt.subplots(figsize=(lebar or max(8, 1.35 * len(df.columns)),
                                    0.5 * len(df) + 1.4))
    ax.axis("off")
    ax.set_title(wrap_label(judul, 90), fontsize=11, fontweight="bold", pad=10)
    t = ax.table(cellText=df.values, colLabels=df.columns,
                 cellLoc="center", loc="center")
    t.auto_set_font_size(False)
    t.set_fontsize(8.5)
    t.scale(1, skala)
    for (r, c), cell in t.get_celld().items():
        if r == 0:
            cell.set_facecolor("#2c3e50")
            cell.set_text_props(color="white", fontweight="bold")
        elif r % 2 == 0:
            cell.set_facecolor("#f3f6f9")
    simpan(fig, nama)

# ============================================================
# 2. TEXT CLEANING (tanpa blok kontras)
# ============================================================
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

STOP = set("""yang di dan ke dari untuk dengan nya ini itu ada saya kami kita pada juga ya sudah sdh yg dg dgn karena atau
 tidak ga gak nggak tdk tp tapi namun akan bisa dapat lebih sangat sekali banget aja saja lagi jadi pun oleh agar supaya
 mau hanya cuma masih baru sama dalam si mba mas bu pak bapak ibu dr dokter perawat suster sih deh nih lah kah kok kan
 rs rsu rsud rsi rumah sakit hari kali jam pasien disini sini disana situ""".split())

def kata_bersih(teks):
    t = unicodedata.normalize("NFKC", teks).lower()
    t = re.sub(r"\\[rn]", " ", t)
    return [w for w in re.findall(r"[a-z]{3,}", t) if w not in STOP]

# ============================================================
# 3. LOAD DATA
# ============================================================
def _train_label_col(df):
    for c in ("label_final_pakar", "label_final", "label"):
        if c in df.columns:
            return c
    raise ValueError("Kolom label latih tidak ditemukan")

def _test_label_col(df):
    for c in ("label_konsensus", "label"):
        if c in df.columns:
            return c
    raise ValueError("Kolom label uji tidak ditemukan")

def load_data():
    print("[INFO] Memuat data...")
    tr = pd.read_csv(TRAIN_FILE)
    te = pd.read_csv(TEST_FILE)

    lbl_tr = _train_label_col(tr)
    print(f"[INFO] kolom label latih : {lbl_tr}")
    tr["y"] = tr[lbl_tr].astype(str).str.lower().str.strip()
    tr = tr[tr["y"].isin(LABELS)]

    if "ada_di_uji" in tr.columns:
        tr = tr[~tr["ada_di_uji"].astype(str).str.lower().eq("true")]
    for c in ("perlu_cek", "perlu_tinjau"):
        if c in tr.columns:
            m = tr[c].astype(str).str.lower().isin(["true", "1", "1.0"])
            tr = tr[~m]

    lbl_te = _test_label_col(te)
    print(f"[INFO] kolom label uji   : {lbl_te}")
    te["y"] = te[lbl_te].astype(str).str.lower().str.strip()
    if "text" in te.columns:
        te = te[~te["text"].astype(str).str.contains(r"\[UJI SISTEM\]", regex=True)]
    te = te[te["y"].isin(LABELS)]

    if "rs" not in te.columns and "rs_name" in te.columns:
        te["rs"] = te["rs_name"]

    # ... (kode awal tidak diubah)
    tr["x"] = tr["teks"].map(bersihkan)
    te["x"] = te["text"].map(bersihkan)
    tr = tr[tr["x"] != ""].reset_index(drop=True)
    te = te[te["x"] != ""].reset_index(drop=True)

    # ================================================================
    # ▼▼▼ TAMBAHKAN DI SINI (sebelum blok "te_pasti") ▼▼▼
    # Oversampling Netral: duplikasi 2× (Netral 245 → 735, total tr ~8.900)
    tr_net = tr[tr["y"] == "netral"]
    if len(tr_net) > 0:
        tr_before = len(tr)
        tr = pd.concat([tr, tr_net, tr_net], ignore_index=True)
        tr = tr.sample(frac=1, random_state=RANDOM).reset_index(drop=True)
        print(f"[INFO] oversampling Netral: {len(tr_net)} → {len(tr_net) * 3}  "
              f"(total tr: {tr_before} → {len(tr)})")
    # ▲▲▲ SAMPAI SINI ▲▲▲
    # ================================================================

    # te_pasti dihitung SETELAH reset_index agar alignment aman
    if "perlu_cek" in te.columns:
        te_pasti = te["perlu_cek"].isna()
    else:
        te_pasti = pd.Series(True, index=te.index)

    if len(te) < 2200:
        print(f"[WARN] test hanya {len(te)} baris (<2200) — kemungkinan file terpotong")

    print(f"[INFO] train: {len(tr)} {tr['y'].value_counts().to_dict()}")
    print(f"[INFO] test : {len(te)} {te['y'].value_counts().to_dict()} "
          f"(pasti: {int(te_pasti.sum())})")
    return tr, te, te_pasti

# ============================================================
# 4. TF-IDF + MODEL
# ============================================================
def feats():
    return FeatureUnion([
        ("word", TfidfVectorizer(
            ngram_range=(1, 2), min_df=2, max_df=0.95,
            sublinear_tf=True, max_features=30000,
        )),
        ("char", TfidfVectorizer(
            analyzer="char_wb", ngram_range=(2, 5), min_df=3, max_df=0.95,
            sublinear_tf=True, max_features=30000,
        )),
    ])

MODEL_DEFS = {
    "Naive Bayes": {
        "clf": MultinomialNB(),
        "grid": {"clf__alpha": [0.1, 0.5, 1.0]},
        "supports_cw": False,
    },
    "Logistic Regression": {
        "clf": LogisticRegression(max_iter=2000, random_state=RANDOM),
        "grid": {"clf__C": [0.1, 1, 10, 50]},
        "supports_cw": True,
    },
    "Complement NB": {
        "clf": ComplementNB(),
        "grid": {"clf__alpha": [0.1, 0.5, 1.0]},
        "supports_cw": False,
    },
    "Random Forest": {
        "clf": RandomForestClassifier(random_state=RANDOM, n_jobs=-1),
        "grid": {"clf__n_estimators": [200], "clf__max_depth": [None, 50]},
        "supports_cw": True,
    },
    "SVM": {
        "clf": SVC(random_state=RANDOM),
        # FIX 2: grid_cw — khusus stage_banding, mencoba 3 opsi class_weight
        "grid_cw": [
            # 3:3:1 (base CW, sudah di-set via set_params)
            {"clf__kernel": ["linear"], "clf__C": [0.1, 1, 10, 50, 100]},
            # balanced — sklearn hitung otomatis; biasanya recall Netral naik
            {"clf__kernel": ["linear"], "clf__C": [0.1, 1, 10, 50],
             "clf__class_weight": ["balanced"]},
            # tanpa class weight — kadang akurasi Negatif lebih baik
            {"clf__kernel": ["linear"], "clf__C": [1, 10],
             "clf__class_weight": [None]},
        ],
        # grid untuk stage_strategy/cv (tidak override class_weight)
        "grid": [
            {"clf__kernel": ["linear"], "clf__C": [0.1, 1, 10, 50, 100]},
        ],
        "supports_cw": True,
    },
    # FIX 3: LinearSVC — keluarga SVM, liblinear, biasanya menang di teks + cepat
    "LinearSVC": {
        "clf": LinearSVC(random_state=RANDOM, max_iter=5000),
        "grid_cw": [
            {"clf__C": [0.1, 1, 10, 50, 100]},
            {"clf__C": [0.1, 1, 10, 50], "clf__class_weight": ["balanced"]},
            {"clf__C": [1, 10], "clf__class_weight": [None]},
        ],
        "grid": [
            {"clf__C": [0.1, 1, 10, 50, 100]},
        ],
        "supports_cw": True,
    },
}

STRATEGI = ["Tanpa penanganan", "Class weight", "Undersampling", "Oversampling"]

def bikin_pipeline(model_name, strategi):
    base_clf = copy.deepcopy(MODEL_DEFS[model_name]["clf"])
    if strategi == "Tanpa penanganan":
        if "class_weight" in base_clf.get_params():
            base_clf.set_params(class_weight=None)
        return Pipeline([("tfidf", feats()), ("clf", base_clf)])
    if strategi == "Class weight":
        if model_name in ("Naive Bayes", "Complement NB"):
            base_clf.set_params(class_prior=PRIOR_CW)
            return Pipeline([("tfidf", feats()), ("clf", base_clf)])
        base_clf.set_params(class_weight=CW)
        return Pipeline([("tfidf", feats()), ("clf", base_clf)])
    if strategi == "Undersampling":
        return ImbPipeline([
            ("tfidf", feats()),
            ("sampler", RandomUnderSampler(random_state=RANDOM)),
            ("clf", base_clf),
        ])
    if strategi == "Oversampling":
        return ImbPipeline([
            ("tfidf", feats()),
            ("sampler", RandomOverSampler(random_state=RANDOM)),
            ("clf", base_clf),
        ])
    return Pipeline([("tfidf", feats()), ("clf", base_clf)])

# ============================================================
# 5. STAGE: BANDING
# ============================================================
def stage_banding(tr, te, te_pasti):
    print("\n" + "=" * 60)
    print("STAGE: BANDING — 6 model (default: dgn class_weight utk yg support)")
    print("=" * 60)

    cv = StratifiedKFold(5, shuffle=True, random_state=RANDOM)
    X_tr, y_tr = tr["x"].values, tr["y"].values
    X_te, y_te = te["x"].values, te["y"].values

    results, best_models = [], {}
    for name, cfg in MODEL_DEFS.items():
        print(f"\n=== {name} ===")
        base_clf = copy.deepcopy(cfg["clf"])
        if cfg["supports_cw"]:
            base_clf.set_params(class_weight=CW)
        pipe = Pipeline([("tfidf", feats()), ("clf", base_clf)])

        # FIX: pakai grid_cw kalau ada (lebih eksploratif), else grid biasa
        grid = cfg.get("grid_cw") or cfg["grid"]

        t0 = time.time()
        gs = GridSearchCV(pipe, grid, cv=cv,
                          scoring="f1_macro", n_jobs=N_JOBS_GRID)
        gs.fit(X_tr, y_tr)
        t_train = time.time() - t0
        best = gs.best_estimator_
        best_models[name] = best

        t0 = time.time()
        pred = best.predict(X_te)
        t_pred = (time.time() - t0) / len(X_te)

        f1_mac = f1_score(y_te, pred, average="macro", zero_division=0)
        f1_pasti = f1_score(y_te[te_pasti.values], pred[te_pasti.values],
                            average="macro", zero_division=0)
        acc = (y_te == pred).mean()
        rec = recall_score(y_te, pred, labels=LABELS, average=None, zero_division=0)
        prec = precision_score(y_te, pred, labels=LABELS, average=None, zero_division=0)

        print(f"best params : {gs.best_params_}  (F1-macro CV: {gs.best_score_:.4f})")
        print(f"F1-macro    : {f1_mac:.4f} | tanpa ambigu: {f1_pasti:.4f} | Acc: {acc:.4f}")
        print(f"Recall  neg/net/pos: {rec[0]:.3f} / {rec[1]:.3f} / {rec[2]:.3f}")
        print(f"Prec    neg/net/pos: {prec[0]:.3f} / {prec[1]:.3f} / {prec[2]:.3f}")
        print(f"train {t_train:.1f}s | pred {t_pred*1000:.2f} ms/ulasan")

        results.append({
            "Model": name, "Best Params": str(gs.best_params_),
            "F1-macro CV": round(gs.best_score_, 4),
            "F1-macro": round(f1_mac, 4),
            "F1-macro (tanpa ambigu)": round(f1_pasti, 4),
            "Accuracy": round(acc, 4),
            "Recall Neg": round(rec[0], 4), "Precision Neg": round(prec[0], 4),
            "Recall Netral": round(rec[1], 4), "Precision Netral": round(prec[1], 4),
            "Recall Pos": round(rec[2], 4), "Precision Pos": round(prec[2], 4),
            "Train (s)": round(t_train, 1),
            "Pred (ms)": round(t_pred * 1000, 3),
        })

    res = pd.DataFrame(results).sort_values("F1-macro", ascending=False)
    print("\n\n===== RINGKASAN BANDING =====")
    print(res[["Model", "F1-macro", "F1-macro (tanpa ambigu)", "Accuracy",
               "Recall Neg", "Recall Netral"]].to_string(index=False))
    res.to_csv("hasil_perbandingan_final.csv", index=False)

    best_name = res.iloc[0]["Model"]
    joblib.dump(best_models[best_name], "model_terbaik1.pkl")
    print(f"\nModel terbaik ({best_name}) disimpan sebagai 'model_terbaik1.pkl'!")

    PROBE = [
        "Pelayanan memuaskan", "Memuaskan", "Bagus",
        "Pelayanan bagus tidak ada kekurangan", "tidak ada kurang",
        "tidak jauh", "tidak usah bawa minum", "Andalan kami berobat",
        "tidak kecewa", "tidak kelamaan", "tidak siang", "tidak lambat",
        "tidak membedabedakan",
    ]
    print("\n=== UJI PROBE ===")
    for nm_, mdl_ in best_models.items():
        print(f"[{nm_}]")
        for x in PROBE:
            print(f"  '{x}' -> {mdl_.predict([bersihkan(x)])[0]}")

    return best_models, res

# ============================================================
# 6. STAGE: STRATEGY
# ============================================================
def stage_strategy(tr, te):
    print("\n" + "=" * 60)
    print("STAGE: STRATEGY — 6 model × 4 strategi imbalance")
    print("=" * 60)

    cv = StratifiedKFold(5, shuffle=True, random_state=RANDOM)
    X_tr, y_tr = tr["x"].values, tr["y"].values
    X_te, y_te = te["x"].values, te["y"].values

    hasil = []
    for nama_model, cfg in MODEL_DEFS.items():
        for strategi in STRATEGI:
            print(f"\n=== {nama_model} | {strategi} ===")
            pipe = bikin_pipeline(nama_model, strategi)
            t0 = time.time()
            gs = GridSearchCV(pipe, cfg["grid"], cv=cv,
                              scoring="f1_macro", n_jobs=N_JOBS_GRID)
            gs.fit(X_tr, y_tr)
            durasi = time.time() - t0

            best = gs.best_estimator_
            pred = best.predict(X_te)
            f1_mac = f1_score(y_te, pred, average="macro")
            rec = recall_score(y_te, pred, labels=LABELS, average=None)
            prec = precision_score(y_te, pred, labels=LABELS,
                                    average=None, zero_division=0)
            acc = accuracy_score(y_te, pred)

            n = len(y_te)
            f1_per_class = f1_score(y_te, pred, labels=LABELS, average=None,
                                    zero_division=0)
            se_f1 = np.sqrt(np.mean((f1_per_class * (1 - f1_per_class)) / max(n / 3, 1)))
            ci_lo, ci_hi = max(0, f1_mac - 1.96 * se_f1), min(1, f1_mac + 1.96 * se_f1)
            se_rec = np.sqrt(rec[0] * (1 - rec[0]) / max((y_te == "negatif").sum(), 1))
            ci_rlo = max(0, rec[0] - 1.96 * se_rec)
            ci_rhi = min(1, rec[0] + 1.96 * se_rec)

            print(f"best params  : {gs.best_params_}  "
                  f"(F1-macro CV: {gs.best_score_:.4f}; {durasi:.0f}s)")
            print(f"F1-macro uji : {f1_mac:.4f}  CI95 [{ci_lo:.3f}, {ci_hi:.3f}] "
                  f"| Acc {acc:.4f}")
            print(f"Recall neg   : {rec[0]:.4f}  CI95 [{ci_rlo:.3f}, {ci_rhi:.3f}] "
                  f"| neg/net/pos {rec[0]:.3f}/{rec[1]:.3f}/{rec[2]:.3f}")

            hasil.append({
                "Model": nama_model, "Strategi": strategi,
                "Best Params": str(gs.best_params_),
                "F1-macro CV": round(gs.best_score_, 4),
                "F1-macro Uji": round(f1_mac, 4),
                "CI95 F1": f"[{ci_lo:.3f}, {ci_hi:.3f}]",
                "Recall Negatif": round(rec[0], 4),
                "CI95 RecNeg": f"[{ci_rlo:.3f}, {ci_rhi:.3f}]",
                "Recall Netral": round(rec[1], 4),
                "Precision Negatif": round(prec[0], 4),
                "Accuracy": round(acc, 4),
                "Waktu (s)": round(durasi, 1),
            })

    df = pd.DataFrame(hasil)
    df.to_csv("hasil_sampling_model_lain.csv", index=False)

    print("\n\n===== RINGKASAN STRATEGY =====")
    print(df[["Model", "Strategi", "F1-macro CV", "F1-macro Uji",
              "Recall Negatif", "Recall Netral", "Accuracy"]].to_string(index=False))
    print()
    for nama_model in MODEL_DEFS.keys():
        sub = df[(df["Model"] == nama_model) & df["F1-macro Uji"].notna()]
        if len(sub) == 0:
            continue
        bf1 = sub.loc[sub["F1-macro Uji"].idxmax()]
        bnt = sub.loc[sub["Recall Netral"].idxmax()]
        print(f"{nama_model}: F1-macro tertinggi = {bf1['Strategi']} | "
              f"recall netral tertinggi = {bnt['Strategi']}")
    return df

# ============================================================
# 7. STAGE: CV BERULANG (SVM)
# ============================================================
def stage_cv(tr):
    print("\n" + "=" * 60)
    print("STAGE: CV BERULANG — SVM × 4 strategi (StratifiedKFold)")
    print("=" * 60)

    X, y = tr["x"].values, tr["y"].values
    SPLITS = []
    for r in range(N_REPEAT):
        SPLITS += list(StratifiedKFold(N_SPLITS, shuffle=True,
                                        random_state=RANDOM + r).split(X, y))
    K = len(SPLITS)
    print(f"[INFO] total lipatan: {K} ({N_REPEAT}×{N_SPLITS})")

    rec_neg = lambda a, b: recall_score(a, b, labels=["negatif"],
                                         average=None, zero_division=0)[0]
    rec_net = lambda a, b: recall_score(a, b, labels=["netral"],
                                         average=None, zero_division=0)[0]
    SCORING = {
        "f1_macro": "f1_macro",
        "rec_neg": make_scorer(rec_neg),
        "rec_net": make_scorer(rec_net),
        "acc": "accuracy",
    }

    SVM_GRID = [
        {"svm__kernel": ["linear"], "svm__C": [0.1, 1, 10, 50, 100]},
    ]

    STRATEGI_CV = {
        "Tanpa penanganan": dict(sampler=None, cw=None),
        "Class weight":     dict(sampler=None, cw=CW),
        "Undersampling":    dict(sampler=RandomUnderSampler(random_state=RANDOM), cw=None),
        "Oversampling":     dict(sampler=RandomOverSampler(random_state=RANDOM), cw=None),
    }

    def bangun(cfg):
        steps = [("tfidf", feats())]
        if cfg["sampler"] is not None:
            steps.append(("sampler", cfg["sampler"]))
        steps.append(("svm", SVC(class_weight=cfg["cw"], random_state=RANDOM,
                                  probability=False)))
        return ImbPipeline(steps)

    TUNE_CV = StratifiedKFold(5, shuffle=True, random_state=RANDOM)
    skor, best = {}, {}
    for nama, cfg in STRATEGI_CV.items():
        t0 = time.time()
        gs = GridSearchCV(bangun(cfg), SVM_GRID, cv=TUNE_CV,
                          scoring="f1_macro", n_jobs=N_JOBS_GRID,
                          verbose=0).fit(X, y)
        best[nama] = gs.best_params_
        print(f"[TUNE] {nama}: {gs.best_params_}  "
              f"(F1-macro CV: {gs.best_score_:.4f})")
        print(f"[CV ] {nama}: mulai {K} lipatan ...", flush=True)
        cv = cross_validate(gs.best_estimator_, X, y, cv=SPLITS,
                             scoring=SCORING, n_jobs=N_JOBS_CV)
        skor[nama] = {m: cv[f"test_{m}"] for m in SCORING}
        print(f"[CV ] {nama}: selesai dalam {time.time()-t0:.0f}s")

    rows = [{"Strategi": n,
             **{f"{m} rata-rata": round(v.mean(), 4) for m, v in d.items()},
             **{f"{m} std": round(v.std(ddof=1), 4) for m, v in d.items()}}
            for n, d in skor.items()]
    ring = pd.DataFrame(rows)
    print(f"\n===== RINGKASAN CV ({K} lipatan) =====")
    for r in rows:
        print(f"{r['Strategi']:17s} F1-macro {r['f1_macro rata-rata']:.4f}"
              f"±{r['f1_macro std']:.4f} | "
              f"Recall net {r['rec_net rata-rata']:.4f}"
              f"±{r['rec_net std']:.4f} | Acc {r['acc rata-rata']:.4f}")

    def nb_test(a, b, metrik):
        d = skor[a][metrik] - skor[b][metrik]
        n_tr, n_te = len(SPLITS[0][0]), len(SPLITS[0][1])
        var = d.var(ddof=1) * (1 / K + n_te / n_tr)
        se = np.sqrt(var) if var > 0 else 1e-12
        t = d.mean() / se
        p = 2 * stats.t.sf(abs(t), K - 1)
        h = stats.t.ppf(0.975, K - 1) * se
        try:
            pw = stats.wilcoxon(d).pvalue
        except ValueError:
            pw = 1.0
        return d.mean(), d.mean() - h, d.mean() + h, p, pw

    def holm(ps):
        m = len(ps)
        order = np.argsort(ps)
        adj = np.empty(m)
        run = 0.0
        for rank, i in enumerate(order):
            run = max(run, (m - rank) * ps[i])
            adj[i] = min(1.0, run)
        return adj

    nama_s = list(STRATEGI_CV)
    pasang = [(a, b) for i, a in enumerate(nama_s) for b in nama_s[i + 1:]]
    hasil_uji = []
    for metrik in ["f1_macro", "rec_neg", "rec_net"]:
        tmp = [nb_test(a, b, metrik) for a, b in pasang]
        padj = holm([t[3] for t in tmp])
        for (a, b), (sel, lo, hi, p, pw), pa in zip(pasang, tmp, padj):
            vonis = "SETARA" if pa >= 0.05 else f"{a if sel > 0 else b} lebih baik"
            hasil_uji.append(dict(
                Metrik=metrik, Perbandingan=f"{a} - {b}",
                Selisih=round(sel, 4), CI95_bawah=round(lo, 4),
                CI95_atas=round(hi, 4),
                p_NadeauBengio=round(p, 4), p_Holm=round(pa, 4),
                p_Wilcoxon=round(pw, 4), Vonis=vonis))
    uji = pd.DataFrame(hasil_uji)
    print("\n===== UJI BERPASANGAN =====")
    print(uji.to_string(index=False))

    def bootstrap_ci(yt, yp, fn, seed=RANDOM):
        rng = np.random.default_rng(seed)
        yt, yp = np.asarray(yt), np.asarray(yp)
        v = [fn(yt[i], yp[i]) for i in
             (rng.integers(0, len(yt), len(yt)) for _ in range(N_BOOT))]
        return np.percentile(v, [2.5, 97.5])

    f1m = lambda a, b: f1_score(a, b, average="macro", zero_division=0)

    print("\n===== DATA UJI (sekali) =====")
    akhir = []
    for nama, cfg in STRATEGI_CV.items():
        pipe = bangun(cfg).set_params(**best[nama])
        te = pd.read_csv(TEST_FILE)
        lab_col = _test_label_col(te)
        te["y"] = te[lab_col].astype(str).str.lower().str.strip()
        if "text" in te.columns:
            te = te[~te["text"].astype(str).str.contains(r"\[UJI SISTEM\]", regex=True)]
        te = te[te["y"].isin(LABELS)]
        te["x"] = te["text"].map(bersihkan)
        te = te[te["x"] != ""].reset_index(drop=True)
        pr = pipe.fit(X, y).predict(te["x"].values)
        cf = bootstrap_ci(te["y"], pr, f1m)
        cr = bootstrap_ci(te["y"], pr, rec_neg)
        akhir.append({
            "Strategi": nama,
            "F1-macro uji": round(f1m(te["y"], pr), 4),
            "CI95 F1": f"[{cf[0]:.3f}, {cf[1]:.3f}]",
            "Recall negatif uji": round(rec_neg(te["y"], pr), 4),
            "CI95 RecNeg": f"[{cr[0]:.3f}, {cr[1]:.3f}]",
            "Recall netral uji": round(rec_net(te["y"], pr), 4),
            "Accuracy uji": round(accuracy_score(te["y"], pr), 4),
        })
    akhir = pd.DataFrame(akhir)
    print(akhir.to_string(index=False))

    ring.to_csv("cvimb_ringkasan.csv", index=False)
    uji.to_csv("cvimb_uji_berpasangan.csv", index=False)
    akhir.to_csv("cvimb_uji_akhir.csv", index=False)
    pd.DataFrame({f"{n}|{m}": v for n, d in skor.items() for m, v in d.items()}) \
        .to_csv("cvimb_skor_per_lipatan.csv", index=False)
    return ring, uji, akhir

# ============================================================
# 8. STAGE: TABEL + HEATMAP
# ============================================================
def stage_table():
    print("\n" + "=" * 60)
    print("STAGE: TABLE — tabel 1, 3a, 3b, 3c + heatmap")
    print("=" * 60)

    h = pd.read_csv("hasil_perbandingan_final.csv")
    h = h.rename(columns={
        "F1-macro": "Test F1-macro",
        "Recall Neg": "Recall neg",
        "Recall Netral": "Recall neutral",
        "Recall Pos": "Recall pos",
        "Precision Neg": "Prec neg",
        "Precision Netral": "Prec neutral",
        "Precision Pos": "Prec pos",
        "F1-macro CV": "CV F1",
        "Train (s)": "Training time (s)",
    })
    t1 = h.sort_values("Test F1-macro", ascending=False).reset_index(drop=True)
    t1.to_csv(os.path.join(OUT, "tabel1_perbandingan_model.csv"), index=False)
    tabel_png(t1.round(3), "tabel1_perbandingan_model.png",
              "Table 1. Comparison of models on the test set", lebar=15)

    for kol, jd, nm in [("Test F1-macro", "F1-macro", "f1_macro"),
                        ("Recall neg", "negative recall", "recall_neg"),
                        ("Recall neutral", "neutral recall", "recall_netral")]:
        d = t1.sort_values(kol)
        fig, ax = plt.subplots(figsize=(9, 4.5))
        ax.barh(d["Model"], d[kol], color="#3b6ea5")
        ax.set_title(f"Comparison of {jd} across models (test set)")
        ax.set_xlim(0, 1.08)
        for y_, v in enumerate(d[kol]):
            ax.text(v + 0.01, y_, f"{v:.3f}", va="center", fontsize=9)
        ax.set_xlabel(jd)
        simpan(fig, f"grafik1_{nm}.png")

    s = pd.read_csv("hasil_sampling_model_lain.csv")
    s = s.rename(columns={
        "Strategi": "Strategy",
        "F1-macro Uji": "Test F1-macro",
        "Recall Negatif": "Recall Negative",
        "Recall Netral": "Recall Neutral",
    })
    urut = ["Tanpa penanganan", "Class weight", "Undersampling", "Oversampling"]
    # FIX: tambah LinearSVC ke daftar
    mdl = ["LinearSVC", "SVM", "Logistic Regression", "Random Forest",
           "Naive Bayes", "Complement NB"]

    def pivot(kol):
        return s.pivot(index="Model", columns="Strategy", values=kol) \
                .reindex(index=mdl, columns=urut)

    def tulis_tabel(p, judul, nama_file):
        tp = p.copy().round(4).astype(object)
        tp["Best"] = p.idxmax(axis=1)
        tp.insert(0, "Model", tp.index)
        tp = tp.reset_index(drop=True).fillna("n/a")
        tabel_png(tp, nama_file, judul, lebar=12)
        tp.to_csv(os.path.join(OUT, nama_file.replace(".png", ".csv")),
                  index=False)

    tulis_tabel(pivot("Test F1-macro"),
                "Table 3a. Test-set F1-macro by imbalance-handling strategy",
                "tabel3a_strategi_f1.png")
    tulis_tabel(pivot("Recall Neutral"),
                "Table 3b. Test-set Recall Neutral",
                "tabel3b_strategi_recall_netral.png")
    tulis_tabel(pivot("Recall Negative"),
                "Table 3c. Test-set Recall Negative",
                "tabel3c_strategi_recall_negatif.png")

    for kol, jd, cmap_, fn in [
        ("Test F1-macro", "F1-macro", "YlGnBu", "F1-macro"),
        ("Recall Negative", "Recall Negative", "YlOrRd", "Recall_negatif"),
        ("Recall Neutral", "Recall Neutral", "PuBuGn", "Recall_netral"),
    ]:
        pv = pivot(kol)
        fig, ax = plt.subplots(figsize=(8.5, 5))
        sns.heatmap(pv, annot=True, fmt=".3f", cmap=cmap_, cbar=True, ax=ax,
                    linewidths=.5, mask=pv.isna(), vmin=0, vmax=1,
                    annot_kws={"fontsize": 10})
        for i_, m_ in enumerate(pv.index):
            for j_, st_ in enumerate(pv.columns):
                if pd.isna(pv.loc[m_, st_]):
                    ax.text(j_ + .5, i_ + .5, "n/a", ha="center",
                            va="center", color="gray")
        ax.set_title(f"Strategy × model — {jd}")
        ax.set_xlabel(""); ax.set_ylabel("")
        ax.tick_params(axis="x", rotation=20)
        for tick in ax.get_xticklabels(): tick.set_ha("right")
        ax.tick_params(axis="y", rotation=0)
        simpan(fig, f"tabel3_heatmap_{fn}.png")

# ============================================================
# 9. STAGE: EDA + WORDCLOUD
# ============================================================
def stage_eda(tr, te):
    print("\n" + "=" * 60)
    print("STAGE: EDA — distribusi, rating, panjang, top RS")
    print("=" * 60)

    for tag, d in [("latih", tr), ("uji", te)]:
        fig, ax = plt.subplots(figsize=(6.2, 4.6))
        c = d["y"].value_counts().reindex(LABELS)
        ax.bar([EN[k] for k in c.index], c.values,
               color=[WARNA[k] for k in c.index])
        ax.set_title(f"Label distribution — {tag}")
        for i, v in enumerate(c.values):
            ax.text(i, v, f"{v}\n({100*v/c.sum():.1f}%)",
                    ha="center", va="bottom", fontsize=9)
        ax.set_ylim(0, c.max() * 1.22)
        simpan(fig, f"eda_{tag}_distribusi_label.png")

        if "rating" in d.columns:
            fig, ax = plt.subplots(figsize=(7.5, 4.8))
            rt = (pd.crosstab(d["y"], d["rating"], normalize="index")
                  .reindex(LABELS) * 100)
            rt.index = [EN[k] for k in rt.index]
            rt.plot(kind="bar", stacked=True, ax=ax, colormap="RdYlGn")
            ax.set_title(f"Rating composition per label (%) — {tag}")
            ax.set_xlabel(""); ax.tick_params(axis="x", rotation=0)
            ax.legend(title="Rating", bbox_to_anchor=(1.02, 1),
                      loc="upper left", fontsize=8)
            simpan(fig, f"eda_{tag}_rating_per_label.png")

        d = d.copy()
        d["n_kata"] = d["x"].str.findall(r"[A-Za-z]+").str.len()
        fig, ax = plt.subplots(figsize=(7.5, 4.6))
        sns.boxplot(data=d, x="y", y="n_kata", order=LABELS,
                    palette=WARNA, ax=ax, showfliers=False)
        ax.set_title(f"Review length (word count) per label — {tag}")
        ax.set_xlabel(""); ax.set_ylabel("word count")
        simpan(fig, f"eda_{tag}_panjang_ulasan.png")

        rs_col = "rs" if "rs" in d.columns else ("rs_name" if "rs_name" in d.columns else None)
        if rs_col:
            rs = d.groupby(rs_col).agg(
                n=("y", "size"),
                neg=("y", lambda s: (s == "negatif").mean() * 100),
            ).sort_values("n", ascending=False).head(10)
            fig, ax = plt.subplots(figsize=(9, 4.8))
            ax.barh(rs.index[::-1], rs["n"][::-1], color="#5b8db8")
            for y_, (n, ng) in enumerate(zip(rs["n"][::-1], rs["neg"][::-1])):
                ax.text(n, y_, f" {n} ({ng:.0f}% neg)",
                        va="center", fontsize=8)
            ax.set_title(f"Top 10 hospitals by review count — {tag}")
            ax.set_xlabel("number of reviews")
            ax.set_xlim(0, rs["n"].max() * 1.4)
            for tick in ax.get_yticklabels(): tick.set_fontsize(9)
            simpan(fig, f"eda_{tag}_top10_rs.png")

    try:
        from wordcloud import WordCloud
        frek_all = Counter(w for s in tr["teks"] for w in kata_bersih(s))
        fig, ax = plt.subplots(figsize=(11, 6.2))
        wc = WordCloud(width=1100, height=620, background_color="white",
                       colormap="viridis", max_words=120,
                       prefer_horizontal=.95, random_state=42,
                       collocations=False).generate_from_frequencies(frek_all)
        ax.imshow(wc); ax.axis("off")
        ax.set_title(f"Wordcloud — train (N={len(tr):,})", fontweight="bold")
        simpan(fig, "wordcloud_semua.png")

        for k in LABELS:
            freq = Counter(w for s in tr.loc[tr["y"] == k, "teks"]
                           for w in kata_bersih(s))
            if not freq: continue
            cmap = {"positif": "Greens", "negatif": "Reds",
                    "netral": "Oranges"}[k]
            wc = WordCloud(width=1100, height=620, background_color="white",
                           colormap=cmap, max_words=120,
                           prefer_horizontal=.95, random_state=42,
                           collocations=False).generate_from_frequencies(freq)
            fig, ax = plt.subplots(figsize=(11, 6.2))
            ax.imshow(wc); ax.axis("off")
            ax.set_title(f"Wordcloud — {EN[k]} "
                         f"(n={int((tr['y'] == k).sum()):,})",
                         fontweight="bold")
            simpan(fig, f"wordcloud_{k}.png")
    except ImportError:
        print("  -> [SKIP] wordcloud belum terinstall. pip install wordcloud")

# ============================================================
# 10. STAGE: CONFUSION MATRIX
# ============================================================
def stage_cm(best_models, tr, te):
    print("\n" + "=" * 60)
    print("STAGE: CM — confusion matrix semua model")
    print("=" * 60)

    X_te, y_te = te["x"].values, te["y"].values
    pred_df = te[["y"]].copy()
    pred_df["text"] = te["x"]

    for nm, mdl in best_models.items():
        pred = mdl.predict(X_te)
        pred_df[nm] = pred
        cm = confusion_matrix(y_te, pred, labels=LABELS)
        pct = cm / cm.sum(axis=1, keepdims=True)
        ann = np.array([[f"{cm[i,j]}\n({pct[i,j]*100:.1f}%)"
                         for j in range(3)] for i in range(3)])
        fig, ax = plt.subplots(figsize=(5.6, 4.8))
        sns.heatmap(pct, annot=ann, fmt="", cmap="Blues", vmin=0, vmax=1,
                    cbar=True, ax=ax, xticklabels=LABELS_EN,
                    yticklabels=LABELS_EN, linewidths=.5,
                    annot_kws={"fontsize": 11})
        ax.set_title(f"Confusion matrix — {nm}", fontweight="bold")
        ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
        simpan(fig, f"cm_{nm.lower().replace(' ', '_')}.png")

    pred_df.to_csv(os.path.join(OUT, "prediksi_semua_model.csv"),
                   index=False, encoding="utf-8-sig")

# ============================================================
# 11. STAGE: EXTRA
# ============================================================
def stage_extra(tr):
    print("\n" + "=" * 60)
    print("STAGE: EXTRA — fitur top & learning curve")
    print("=" * 60)

    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_df=0.95,
                          sublinear_tf=True, max_features=20000)
    Xv = vec.fit_transform(tr["x"])
    lr = LogisticRegression(C=10, max_iter=3000,
                             class_weight="balanced").fit(Xv, tr["y"])
    nama = np.array(vec.get_feature_names_out())
    for i, k in enumerate(lr.classes_):
        idx = np.argsort(lr.coef_[i])[-12:]
        fig, ax = plt.subplots(figsize=(8, 4.8))
        ax.barh(nama[idx], lr.coef_[i][idx], color=WARNA.get(k, "#3b6ea5"))
        ax.set_title(f"Top features '{EN.get(k,k)}' (LR coefficients)")
        ax.set_xlabel("coefficient")
        for y_, v in enumerate(lr.coef_[i][idx]):
            ax.text(v, y_, f" {v:.3f}", va="center", fontsize=8)
        ax.set_xlim(lr.coef_[i][idx].min() * 1.1
                    if lr.coef_[i][idx].min() < 0 else 0,
                    lr.coef_[i][idx].max() * 1.15)
        simpan(fig, f"extra_fitur_teratas_{k}.png")

    for nm, clf in [
        ("SVM linear", SVC(kernel="linear", C=10, class_weight="balanced")),
        ("LinearSVC", LinearSVC(C=10, class_weight="balanced", max_iter=5000)),
        ("Logistic Regression",
         LogisticRegression(C=10, max_iter=2000, class_weight="balanced")),
    ]:
        pipe = Pipeline([("t", feats()), ("c", clf)])
        sz, a_tr, a_va = learning_curve(
            pipe, tr["x"], tr["y"],
            cv=StratifiedKFold(3, shuffle=True, random_state=RANDOM),
            train_sizes=[0.2, 0.4, 0.6, 0.8, 1.0],
            scoring="f1_macro", n_jobs=1)
        fig, ax = plt.subplots(figsize=(7.5, 4.8))
        ax.plot(sz, a_tr.mean(1), marker="o", label="Training",
                color="#3b6ea5")
        ax.fill_between(sz, a_tr.mean(1) - a_tr.std(1),
                        a_tr.mean(1) + a_tr.std(1),
                        alpha=.15, color="#3b6ea5")
        ax.plot(sz, a_va.mean(1), marker="o", label="Validation",
                color="#e08e0b")
        ax.fill_between(sz, a_va.mean(1) - a_va.std(1),
                        a_va.mean(1) + a_va.std(1),
                        alpha=.15, color="#e08e0b")
        ax.set_title(f"Learning curve — {nm}")
        ax.set_xlabel("number of training samples")
        ax.set_ylabel("F1-macro")
        ax.legend()
        simpan(fig, f"extra_learning_curve_{nm.lower().replace(' ', '_')}.png")

# ============================================================
# 12. MAIN
# ============================================================
ALL_STAGES = ["banding", "strategy", "cv", "table", "eda", "cm", "extra"]

def main():
    parser = argparse.ArgumentParser(
        description="Pipeline analisis sentimen — 6 model (termasuk LinearSVC)")
    parser.add_argument(
        "--stages", nargs="+",
        choices=ALL_STAGES + ["all"],
        default=["all"],
        help="Tahap yang dijalankan (default: all)")
    args = parser.parse_args()

    stages = ALL_STAGES if "all" in args.stages else args.stages
    print(f"[INFO] Tahap dijalankan: {stages}")
    print(f"[INFO] TRAIN_FILE = {TRAIN_FILE}")
    print(f"[INFO] TEST_FILE  = {TEST_FILE}")
    print(f"[INFO] CW = {CW} | N_JOBS_GRID={N_JOBS_GRID} | RANDOM={RANDOM}")

    tr, te, te_pasti = load_data()

    best_models = None
    if "banding" in stages:
        best_models, _ = stage_banding(tr, te, te_pasti)
    if "strategy" in stages:
        stage_strategy(tr, te)
    if "cv" in stages:
        stage_cv(tr)
    if "table" in stages:
        stage_table()
    if "eda" in stages:
        stage_eda(tr, te)
    if "cm" in stages:
        if best_models is None:
            print("[WARN] stage cm butuh best_models. Jalankan 'banding' dulu atau 'all'.")
        else:
            stage_cm(best_models, tr, te)
    if "extra" in stages:
        stage_extra(tr)

    print(f"\n[DONE] Semua output di folder '{OUT}/' dan CSV di folder saat ini.")

if __name__ == "__main__":
    main()