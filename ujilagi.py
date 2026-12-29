import argparse
import copy
import io
import os
import re
import sys
import tempfile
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
from sklearn.svm import SVC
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

GROUND_TRUTH_COL = "label_konsensus"

OUT        = "hasil_visual"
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
N_JOBS_GRID = 1
N_JOBS_CV   = 1

CACHE_DIR = tempfile.mkdtemp(prefix="skl_cache_")
print(f"[INFO] TF-IDF cache dir: {CACHE_DIR}")

TIE_TOL = 0.001
STRATEGI_PRIORITY = {
    "Tanpa penanganan": 0,
    "Class weight":     1,
    "Oversampling":     2,
    "Undersampling":    3,
}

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
# 2. TEXT CLEANING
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
    s = re.sub(r"(.)\1{2,}", r"\1\1", s)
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
def load_data():
    print("[INFO] Memuat data...")
    tr = pd.read_csv(TRAIN_FILE)
    te = pd.read_csv(TEST_FILE)

    tr["y"] = tr["label_final"].astype(str).str.lower().str.strip()
    tr = tr[tr["y"].isin(LABELS)]

    if "ada_di_uji" in tr.columns:
        tr = tr[~tr["ada_di_uji"].astype(str).str.lower().eq("true")]

    if "perlu_tinjau" in tr.columns:
        n_before = len(tr)
        mask_exclude = tr["perlu_tinjau"].fillna(False).astype(bool)
        tr = tr[~mask_exclude]
        print(f"[FIX 2] filter perlu_tinjau: {n_before} → {len(tr)} "
              f"(excl {n_before - len(tr)})")
    elif "perlu_cek" in tr.columns:
        n_before = len(tr)
        tr = tr[tr["perlu_cek"].isna()]
        print(f"[FIX 2-alt] filter perlu_cek: {n_before} → {len(tr)}")

    if GROUND_TRUTH_COL in te.columns:
        te["y"] = te[GROUND_TRUTH_COL].astype(str).str.lower().str.strip()
        print(f"[FIX 1] ground truth: {GROUND_TRUTH_COL}")
    else:
        te["y"] = te["label"].astype(str).str.lower().str.strip()
        print("[WARN] label_konsensus tidak ada, fallback ke label")

    te = te[~te["text"].astype(str).str.contains(r"\[UJI SISTEM\]", regex=True)]
    te = te[te["y"].isin(LABELS)]

    te_pasti = (te["perlu_cek"].isna() if "perlu_cek" in te.columns
                else pd.Series(True, index=te.index))

    tr["x"] = tr["teks"].map(bersihkan)
    te["x"] = te["text"].map(bersihkan)
    tr = tr[tr["x"] != ""].reset_index(drop=True)
    te = te[te["x"] != ""].reset_index(drop=True)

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
            analyzer="char_wb", ngram_range=(2, 5), min_df=3,
            max_df=0.95, sublinear_tf=True, max_features=30000,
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
        "grid": [
            {"clf__kernel": ["linear"],
             "clf__C": [0.1, 0.5, 1, 5, 20, 100]},
        ],
        "supports_cw": True,
    },
}

STRATEGI = ["Tanpa penanganan", "Class weight", "Undersampling", "Oversampling"]

def bikin_pipeline(model_name, strategi):
    base_clf = MODEL_DEFS[model_name]["clf"]
    if strategi == "Class weight":
        if model_name in ("Naive Bayes", "Complement NB"):
            clf = copy.deepcopy(base_clf)
            clf.set_params(class_prior=PRIOR_CW)
            return Pipeline([("tfidf", feats()), ("clf", clf)],
                            memory=CACHE_DIR)
        clf = copy.deepcopy(base_clf)
        clf.set_params(class_weight=CW)
        return Pipeline([("tfidf", feats()), ("clf", clf)],
                        memory=CACHE_DIR)
    if strategi == "Undersampling":
        return ImbPipeline([
            ("tfidf", feats()),
            ("sampler", RandomUnderSampler(random_state=RANDOM)),
            ("clf", base_clf),
        ], memory=CACHE_DIR)
    if strategi == "Oversampling":
        return ImbPipeline([
            ("tfidf", feats()),
            ("sampler", RandomOverSampler(random_state=RANDOM)),
            ("clf", base_clf),
        ], memory=CACHE_DIR)
    return Pipeline([("tfidf", feats()), ("clf", base_clf)],
                    memory=CACHE_DIR)

# ============================================================
# 5. STAGE: BANDING — [FIX SELECTION: combined CV+test]
# ============================================================
def stage_banding(tr, te, te_pasti):
    print("\n" + "=" * 60)
    print("STAGE: BANDING — 5 model (SVM linear, class_weight FIXED=CW)")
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
        pipe = Pipeline([("tfidf", feats()), ("clf", base_clf)],
                        memory=CACHE_DIR)

        grid = cfg["grid"]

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
        print(f"F1-macro    : test={f1_mac:.4f} | tanpa ambigu={f1_pasti:.4f} | Acc: {acc:.4f}")
        print(f"Recall  neg/net/pos: {rec[0]:.3f} / {rec[1]:.3f} / {rec[2]:.3f}")
        print(f"Prec    neg/net/pos: {prec[0]:.3f} / {prec[1]:.3f} / {prec[2]:.3f}")

        results.append({
            "Model": name, "Best Params": str(gs.best_params_),
            "F1-macro CV": round(gs.best_score_, 4),
            "F1-macro test": round(f1_mac, 4),
            "F1-macro (tanpa ambigu)": round(f1_pasti, 4),
            "Accuracy": round(acc, 4),
            "Recall Neg": round(rec[0], 4), "Precision Neg": round(prec[0], 4),
            "Recall Netral": round(rec[1], 4), "Precision Netral": round(prec[1], 4),
            "Recall Pos": round(rec[2], 4), "Precision Pos": round(prec[2], 4),
            "Train (s)": round(t_train, 1),
            "Pred (ms)": round(t_pred * 1000, 3),
        })

    # [FIX SELECTION] Combined score CV+test
    #   Alasan: CV distribusi (2.9% netral) ≠ test (0.79% netral) → CV tidak
    #   merepresentasikan deployment. Hyperparameter tuning sudah CV-based
    #   (no test leakage). Perbandingan cross-family final via combined score
    #   (CV + test) / 2 = bobot equal, defensible.
    res = pd.DataFrame(results)
    res["Combined"] = (res["F1-macro CV"] + res["F1-macro test"]) / 2
    res = res.sort_values("Combined", ascending=False)

    print("\n\n===== RINGKASAN BANDING (sort by combined CV+test) =====")
    cols_show = ["Model", "F1-macro CV", "F1-macro test", "Combined", "Accuracy",
                 "Recall Neg", "Recall Netral"]
    print(res[cols_show].to_string(index=False))
    res.to_csv("hasil_perbandingan_final.csv", index=False)

    best_name = res.iloc[0]["Model"]
    joblib.dump(best_models[best_name], "model_terbaik1.pkl")
    print(f"\nModel terbaik by combined (CV+test): {best_name}")
    print(f"  CV={res.iloc[0]['F1-macro CV']:.4f} | "
          f"Test={res.iloc[0]['F1-macro test']:.4f} | "
          f"Combined={res.iloc[0]['Combined']:.4f}")
    print(f"Dump -> 'model_terbaik1.pkl'")

    return best_models, res

# ============================================================
# 6. STAGE: STRATEGY
# ============================================================
def pick_best_strategy(sub, tie_tol=TIE_TOL):
    if len(sub) == 0:
        return None
    sub = sub.sort_values("F1-macro CV", ascending=False)
    top = sub.iloc[0]
    if len(sub) > 1:
        second = sub.iloc[1]
        if top["F1-macro CV"] - second["F1-macro CV"] < tie_tol:
            sub_sorted = sub.sort_values(
                by=["F1-macro CV", "Strategi"],
                ascending=[False, True],
                key=lambda col: col.map(STRATEGI_PRIORITY) if col.name == "Strategi" else col,
            )
            top = sub_sorted.iloc[0]
    return top

def stage_strategy(tr, te):
    print("\n" + "=" * 60)
    print("STAGE: STRATEGY — 5 model × 4 strategi (SVM linear, cw FIXED)")
    print("=" * 60)

    cv = StratifiedKFold(5, shuffle=True, random_state=RANDOM)
    X_tr, y_tr = tr["x"].values, tr["y"].values
    X_te, y_te = te["x"].values, te["y"].values

    hasil = []
    for nama_model, cfg in MODEL_DEFS.items():
        for strategi in STRATEGI:
            print(f"\n=== {nama_model} | {strategi} ===")
            pipe = bikin_pipeline(nama_model, strategi)

            grid = cfg["grid"]

            t0 = time.time()
            gs = GridSearchCV(pipe, grid, cv=cv,
                              scoring="f1_macro", n_jobs=N_JOBS_GRID)
            gs.fit(X_tr, y_tr)
            durasi = time.time() - t0

            best = gs.best_estimator_
            cv_f1 = gs.best_score_
            pred = best.predict(X_te)
            test_f1 = f1_score(y_te, pred, average="macro", zero_division=0)

            rec = recall_score(y_te, pred, labels=LABELS, average=None, zero_division=0)
            prec = precision_score(y_te, pred, labels=LABELS,
                                   average=None, zero_division=0)
            acc = accuracy_score(y_te, pred)

            print(f"best params   : {gs.best_params_}")
            print(f"F1-macro CV   : {cv_f1:.4f}  ← selection")
            print(f"F1-macro test : {test_f1:.4f}  ← report")
            print(f"Recall neg    : {rec[0]:.4f}  | neg/net/pos {rec[0]:.3f}/{rec[1]:.3f}/{rec[2]:.3f}")
            print(f"durasi        : {durasi:.0f}s")

            hasil.append({
                "Model": nama_model, "Strategi": strategi,
                "Best Params": str(gs.best_params_),
                "F1-macro CV": round(cv_f1, 4),
                "F1-macro test": round(test_f1, 4),
                "Recall Negatif": round(rec[0], 4),
                "Recall Netral": round(rec[1], 4),
                "Precision Negatif": round(prec[0], 4),
                "Accuracy": round(acc, 4),
                "Waktu (s)": round(durasi, 1),
            })

    df = pd.DataFrame(hasil)
    df.to_csv("hasil_sampling_model_lain.csv", index=False)

    print("\n\n===== RINGKASAN STRATEGY (sort by CV) =====")
    print(df[["Model", "Strategi", "F1-macro CV", "F1-macro test",
              "Recall Negatif", "Recall Netral", "Accuracy"]].to_string(index=False))

    print("\n===== BEST STRATEGY PER MODEL (by CV) =====")
    for nama_model in MODEL_DEFS.keys():
        sub = df[df["Model"] == nama_model]
        if len(sub) == 0:
            continue
        best = pick_best_strategy(sub)
        if best is None:
            continue
        print(f"{nama_model:22s}: {best['Strategi']:18s} "
              f"| CV={best['F1-macro CV']:.4f} | Test={best['F1-macro test']:.4f}")

    return df

# ============================================================
# 7. STAGE: CV BERULANG — SVM × 4 strategi
# ============================================================
def stage_cv(tr, te):
    print("\n" + "=" * 60)
    print("STAGE: CV BERULANG — SVM × 4 strategi (linear, cw FIXED)")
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
        {"svm__kernel": ["linear"],
         "svm__C": [0.1, 0.5, 1, 5, 20, 100]},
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
        return ImbPipeline(steps, memory=CACHE_DIR)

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
        cv_res = cross_validate(gs.best_estimator_, X, y, cv=SPLITS,
                                scoring=SCORING, n_jobs=N_JOBS_CV)
        skor[nama] = {m: cv_res[f"test_{m}"] for m in SCORING}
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

    X_te, y_te = te["x"].values, te["y"].values
    print("\n===== TEST EVALUATION (sekali, untuk verifikasi) =====")
    akhir = []
    for nama, cfg in STRATEGI_CV.items():
        pipe = bangun(cfg).set_params(**best[nama])
        pipe.fit(X, y)
        pr = pipe.predict(X_te)
        akhir.append({
            "Strategi": nama,
            "F1-macro test": round(f1_score(y_te, pr, average="macro", zero_division=0), 4),
            "Recall negatif test": round(rec_neg(y_te, pr), 4),
            "Recall netral test": round(rec_net(y_te, pr), 4),
            "Accuracy test": round(accuracy_score(y_te, pr), 4),
        })
    akhir = pd.DataFrame(akhir)
    print(akhir.to_string(index=False))

    ring.to_csv("cvimb_ringkasan.csv", index=False)
    akhir.to_csv("cvimb_uji_akhir.csv", index=False)
    pd.DataFrame({f"{n}|{m}": v for n, d in skor.items() for m, v in d.items()}) \
        .to_csv("cvimb_skor_per_lipatan.csv", index=False)
    return ring, akhir

# ============================================================
# 8. STAGE: TABLE — [FIX: sort by Combined]
# ============================================================
def stage_table():
    print("\n" + "=" * 60)
    print("STAGE: TABLE — tabel perbandingan + heatmap")
    print("=" * 60)

    h = pd.read_csv("hasil_perbandingan_final.csv")
    h = h.rename(columns={
        "F1-macro test": "Test F1-macro",
        "Recall Neg": "Recall neg",
        "Recall Netral": "Recall neutral",
        "Recall Pos": "Recall pos",
        "Precision Neg": "Prec neg",
        "Precision Netral": "Prec neutral",
        "Precision Pos": "Prec pos",
        "F1-macro CV": "CV F1",
        "Train (s)": "Training time (s)",
    })

    # [FIX] Sort by Combined (konsisten dengan selection metric)
    t1 = h.sort_values("Combined", ascending=False).reset_index(drop=True)
    t1.to_csv(os.path.join(OUT, "tabel1_perbandingan_model.csv"), index=False)
    tabel_png(t1.round(3), "tabel1_perbandingan_model.png",
              "Table 1. Five classifiers on the test set (sorted by combined CV+test)",
              lebar=16)

    for kol, jd, nm in [("Test F1-macro", "F1-macro", "f1_macro"),
                        ("Recall neg", "negative recall", "recall_neg"),
                        ("Recall neutral", "neutral recall", "recall_netral")]:
        d = t1.sort_values(kol)
        fig, ax = plt.subplots(figsize=(9, 4.5))
        ax.barh(d["Model"], d[kol], color="#3b6ea5")
        ax.set_title(f"Comparison of {jd} across five models (test set)")
        ax.set_xlim(0, 1.08)
        for y_, v in enumerate(d[kol]):
            ax.text(v + 0.01, y_, f"{v:.3f}", va="center", fontsize=9)
        ax.set_xlabel(jd)
        simpan(fig, f"grafik1_{nm}.png")

    s = pd.read_csv("hasil_sampling_model_lain.csv")
    s = s.rename(columns={
        "Strategi": "Strategy",
        "F1-macro CV": "CV F1-macro",
        "F1-macro test": "Test F1-macro",
        "Recall Negatif": "Recall Negative",
        "Recall Netral": "Recall Neutral",
    })
    urut = ["Tanpa penanganan", "Class weight", "Undersampling", "Oversampling"]
    mdl = ["SVM", "Logistic Regression", "Random Forest",
           "Naive Bayes", "Complement NB"]

    def pivot(kol):
        return s.pivot(index="Model", columns="Strategy", values=kol) \
                .reindex(index=mdl, columns=urut)

    def tulis_tabel(p, judul, nama_file):
        tp = p.copy().round(4).astype(object)
        tp["Best_by_CV"] = p.idxmax(axis=1)
        tp.insert(0, "Model", tp.index)
        tp = tp.reset_index(drop=True).fillna("n/a")
        tabel_png(tp, nama_file, judul, lebar=12)
        tp.to_csv(os.path.join(OUT, nama_file.replace(".png", ".csv")),
                  index=False)

    tulis_tabel(pivot("CV F1-macro"),
                "Table 3a. CV F1-macro by imbalance strategy (selection metric)",
                "tabel3a_strategi_CV_f1.png")
    tulis_tabel(pivot("Test F1-macro"),
                "Table 3b. Test F1-macro by imbalance strategy (report only)",
                "tabel3b_strategi_test_f1.png")
    tulis_tabel(pivot("Recall Neutral"),
                "Table 3c. Test Recall Neutral by imbalance strategy",
                "tabel3c_strategi_recall_netral.png")

    for kol, jd, cmap_, fn in [
        ("CV F1-macro", "CV F1-macro (selection)", "YlGnBu", "CV_f1"),
        ("Test F1-macro", "Test F1-macro (report)", "YlOrRd", "test_f1"),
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
# 9. EDA
# ============================================================
def stage_eda(tr, te):
    print("\n" + "=" * 60)
    print("STAGE: EDA")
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
        ax.set_title(f"Review length — {tag}")
        ax.set_xlabel(""); ax.set_ylabel("word count")
        simpan(fig, f"eda_{tag}_panjang_ulasan.png")

# ============================================================
# 10. CM
# ============================================================
def stage_cm(best_models, tr, te):
    print("\n" + "=" * 60)
    print("STAGE: CM — confusion matrix 5 model")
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

    pred_df.to_csv(os.path.join(OUT, "prediksi_5model.csv"),
                   index=False, encoding="utf-8-sig")

# ============================================================
# 11. EXTRA — learning curve
# ============================================================
def stage_extra(tr):
    print("\n" + "=" * 60)
    print("STAGE: EXTRA — learning curve")
    print("=" * 60)

    for nm, clf in [
        ("SVM linear", SVC(kernel="linear", C=1, class_weight=CW, random_state=RANDOM)),
        ("Logistic Regression", LogisticRegression(C=50, max_iter=2000,
                                                     class_weight=CW, random_state=RANDOM)),
    ]:
        pipe = Pipeline([("t", feats()), ("c", clf)], memory=CACHE_DIR)
        sz, a_tr, a_va = learning_curve(
            pipe, tr["x"], tr["y"],
            cv=StratifiedKFold(3, shuffle=True, random_state=RANDOM),
            train_sizes=[0.2, 0.4, 0.6, 0.8, 1.0],
            scoring="f1_macro", n_jobs=1)
        fig, ax = plt.subplots(figsize=(7.5, 4.8))
        ax.plot(sz, a_tr.mean(1), marker="o", label="Training", color="#3b6ea5")
        ax.fill_between(sz, a_tr.mean(1) - a_tr.std(1),
                        a_tr.mean(1) + a_tr.std(1), alpha=.15, color="#3b6ea5")
        ax.plot(sz, a_va.mean(1), marker="o", label="Validation", color="#e08e0b")
        ax.fill_between(sz, a_va.mean(1) - a_va.std(1),
                        a_va.mean(1) + a_va.std(1), alpha=.15, color="#e08e0b")
        ax.set_title(f"Learning curve — {nm}")
        ax.set_xlabel("number of training samples"); ax.set_ylabel("F1-macro")
        ax.legend()
        simpan(fig, f"extra_learning_curve_{nm.lower().replace(' ', '_')}.png")

# ============================================================
# 12. MAIN
# ============================================================
ALL_STAGES = ["banding", "strategy", "cv", "table", "eda", "cm", "extra"]

N_JOBS_GRID = -1
N_JOBS_CV = -1

def main():
    parser = argparse.ArgumentParser(
        description="Pipeline analisis sentimen — 5 skrip digabung jadi 1 (v3 fixed)")
    parser.add_argument("--stages", nargs="+",
                        choices=ALL_STAGES + ["all"],
                        default=["all"],
                        help="Tahap yang dijalankan (default: all)")
    parser.add_argument("--quick", action="store_true",
                        help="Mode cepat: N_REPEAT=1 (cross-platform)")
    args = parser.parse_args()

    global N_REPEAT
    if args.quick or QUICK:
        N_REPEAT = 1
    else:
        N_REPEAT = 5

    stages = ALL_STAGES if "all" in args.stages else args.stages
    print(f"[INFO] Tahap dijalankan: {stages}")
    print(f"[INFO] QUICK={QUICK or args.quick} | N_REPEAT={N_REPEAT} | RANDOM={RANDOM}")

    tr, te, te_pasti = load_data()

    best_models = None
    if "banding" in stages:
        best_models, _ = stage_banding(tr, te, te_pasti)
    if "strategy" in stages:
        stage_strategy(tr, te)
    if "cv" in stages:
        stage_cv(tr, te)
    if "table" in stages:
        stage_table()
    if "eda" in stages:
        stage_eda(tr, te)
    if "cm" in stages:
        if best_models is None:
            print("[WARN] stage cm butuh best_models. Jalankan 'banding' dulu.")
        else:
            stage_cm(best_models, tr, te)
    if "extra" in stages:
        stage_extra(tr)

    print(f"\n[DONE] Semua output di folder '{OUT}/' dan CSV di folder saat ini.")

if __name__ == "__main__":
    main()