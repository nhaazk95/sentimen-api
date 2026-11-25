# full_analysis.py — VERSI DIPERBAIKI
# Semua angka disinkronkan dengan output eksperimen aktual.

import os
import re
import sys
import io
import textwrap
import unicodedata
import warnings
from collections import Counter

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns

warnings.filterwarnings("ignore")

OUT = "hasil_visual"
os.makedirs(OUT, exist_ok=True)

LABELS = ["negatif", "netral", "positif"]
EN = {"negatif": "Negative", "netral": "Neutral", "positif": "Positive"}
LABELS_EN = [EN[k] for k in LABELS]
WARNA = {"negatif": "#d9534f", "netral": "#f0ad4e", "positif": "#5cb85c"}
WARNA_EN = {EN[k]: v for k, v in WARNA.items()}
BAGIAN = set(sys.argv[1:]) or {"tabel", "cm", "eda", "wordcloud", "extra"}
sns.set_theme(style="whitegrid", font_scale=1.0)
plt.rcParams.update({"figure.dpi": 130, "savefig.bbox": "tight"})

# =====================================================================
# KOORDINAT RS (tidak berubah)
# =====================================================================
KOORDINAT_RS = {
    "RSUD Ajibarang": (-7.412606816079706, 109.07927691937125),
    "RS Santa Elisabeth": (-7.3592704020375965, 109.23562822854198),
    "RS Islam Purwokerto": (-7.418422380379064, 109.21289982209022),
    "RSU Siaga Medika": (-7.5253730536097265, 109.29344635092632),
    "RSU Wiradadi Husada": (-7.458980524472571, 109.2718327045503),
    "RSU Hidayah": (-7.391309544597736, 109.25404412854198),
    "RSU Bunda": (-7.428818924436796, 109.25352679325412),
    "RSU Ananda": (-7.3896785437550045, 109.22330625529057),
    "RSU Sinar Kasih": (-7.4254277393692645, 109.2617808490737),
    "RSU Medika Lestari": (-7.592364839268939, 109.27478183743457),
    "RSUD Prof. Dr. Margono Soekarjo": (-7.437267721387998, 109.26725551838497),
    "RSUD Banyumas": (-7.5296745462380645, 109.29232194722104),
    "RSU Dadi Keluarga": (-7.447576218569476, 109.25292410489324),
    "RSU An-Nikmah Wangon": (-7.517895014252982, 109.06226633558195),
    "RSIA Budhi Asih": (-7.433050642506938, 109.24087505092629),
    "RSIA Bunda Arif": (-7.420451108570879, 109.24306387605714),
    "RS PKU Muhammadiyah Amanah Sumpiuh": (-7.611274551083371, 109.35527516441805),
    "RSKB Mitra Ariva": (-7.408133467926137, 109.0834750914015),
    "RS Orthopaedi Purwokerto": (-7.442667077390738, 109.27263873558198),
    "RS Jatiwinangun": (-7.416814057694569, 109.2435976625654),
    "RSGMP UNSOED": (-7.410368390437872, 109.25357422151436),
    "RS Khusus Mata Purwokerto": (-7.440455314694081, 109.23256818103307),
    "RS Hermina Purwokerto": (-7.420237184062482, 109.20256389267944),
    "RS TK. III Wijayakusuma Purwokerto": (-7.4149351058644895, 109.24556946569088),
    "RS JIH Purwokerto": (-7.410036033339998, 109.27435090986845)
}

def _norm_nama(s):
    s = str(s).lower().replace("purwokerto", "").replace("prof. dr.", "").replace("prof dr", "")
    s = re.sub(r"[^a-z0-9 ]", "", s)
    return " ".join(s.split())

KOORD_NORM = {_norm_nama(k): v for k, v in KOORDINAT_RS.items()}

def get_coord(rs_name):
    n = _norm_nama(rs_name)
    if n in KOORD_NORM:
        return KOORD_NORM[n]
    for k, v in KOORD_NORM.items():
        if k in n or n in k:
            return v
    return (None, None)

def standardize_rs_name(name):
    name = str(name).upper()
    name = name.replace("PURWOKERTO", "").replace("PROF. DR.", "").replace("PROF DR", "")
    name = re.sub(r"[^A-Z0-9 ]", "", name)
    name = re.sub(r"\s+", " ", name).strip()
    if "RSGMP" in name and "UNSOED" in name: return "RSGMP UNSOED"
    if "PKU" in name and "SUMPIUH" in name: return "RS PKU MUHAMMADIYAH SUMPIUH"
    if "WIJAYAKUSUMA" in name: return "RS TK III WIJAYAKUSUMA"
    if "MARGONO" in name: return "RSUD MARGONO SOEKARJO"
    if "JIH" in name: return "RS JIH"
    if "HERMINA" in name: return "RS HERMINA"
    if "AN NIKMAH" in name or "AN-NIKMAH" in name: return "RSU AN-NIKMAH WANGON"
    if "BUNDA ARIF" in name: return "RSIA BUNDA ARIF"
    return name.title()

# ------------------------------------------------------------------ util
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
    fig, ax = plt.subplots(figsize=(lebar or max(8, 1.35 * len(df.columns)), 0.5 * len(df) + 1.4))
    ax.axis("off")
    ax.set_title(wrap_label(judul, 90), fontsize=11, fontweight="bold", pad=10)
    t = ax.table(cellText=df.values, colLabels=df.columns, cellLoc="center", loc="center")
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

# ------------------------------------------------------------------ data
def baca_data():
    tr = pd.read_csv("train_fixed.csv")
    te = pd.read_csv("test2_final_no_dup.csv")
    te = te[~te["text"].astype(str).str.contains(r"\[UJI SISTEM\]", regex=True)]

    a = pd.DataFrame(dict(
        rs=tr["rs"].apply(standardize_rs_name),
        rating=pd.to_numeric(tr["rating"], errors="coerce"),
        tanggal=pd.to_datetime(tr["tanggal_ulasan"], errors="coerce"),
        teks=tr["teks"].astype(str),
        label=tr["label_final"].astype(str).str.lower(),
        perlu_cek=tr["perlu_cek"].notna(),
        data="Train"))

    b = pd.DataFrame(dict(
        rs=te["rs_name"].apply(standardize_rs_name),
        rating=pd.to_numeric(te["rating"], errors="coerce"),
        tanggal=pd.to_datetime(te["published_at"], errors="coerce", utc=True).dt.tz_localize(None),
        teks=te["text"].astype(str),
        label=te["label"].astype(str).str.lower(),
        perlu_cek=te["perlu_cek"].notna(),
        data="Test"))

    d = pd.concat([a, b], ignore_index=True)
    d = d[d["label"].isin(LABELS)].copy()
    d["label_en"] = d["label"].map(EN)
    d["teks_bersih"] = d["teks"].map(lambda s: re.sub(r"\\[rn]|<br>|[\r\n]+", " ", s).strip())
    d["n_kata"] = d["teks_bersih"].str.findall(r"[A-Za-z]+").str.len()
    d["n_char"] = d["teks_bersih"].str.len()
    d["ada_emoji"] = d["teks_bersih"].str.contains(r"[\U0001F300-\U0001FAFF\u2600-\u27BF]", regex=True)

    coords = d["rs"].apply(get_coord)
    d["lat"] = [c[0] for c in coords]
    d["lon"] = [c[1] for c in coords]
    return d

STOP = set("""yang di dan ke dari untuk dengan nya ini itu ada saya kami kita pada juga ya sudah sdh yg dg dgn karena atau
 tidak ga gak nggak tdk tp tapi namun akan bisa dapat lebih sangat sekali banget aja saja lagi jadi pun oleh agar supaya
 mau hanya cuma masih baru sama dalam si mba mas bu pak bapak ibu dr dokter perawat suster sih deh nih lah kah kok kan
 rs rsu rsud rsi rumah sakit hari kali jam pasien disini sini disana situ""".split())

def kata_bersih(teks):
    t = unicodedata.normalize("NFKC", teks).lower()
    t = re.sub(r"\\[rn]", " ", t)
    return [w for w in re.findall(r"[a-z]{3,}", t) if w not in STOP]

# =====================================================================
# ✅ DATA HASIL — DISINKRONKAN DENGAN OUTPUT bandingkanmodel.py
# Sumber: output "RINGKASAN" dari bandingkanmodel.py
# =====================================================================
HASIL_BANDINGKAN = pd.DataFrame([
    # Model, CV F1, Test F1, F1 w/o ambig, Acc, RecNeg, RecNet, RecPos, PrecNeg, PrecNet, PrecPos, Time(s)
    ["SVM",                 0.8322, 0.8648, 0.8810, 0.9842, 0.9448, 0.6129, 0.993, 0.9506, 0.7037, 0.990, 8755.7],
    ["Logistic Regression", 0.8266, 0.8499, 0.8662, 0.9838, 0.9571, 0.5161, 0.993, 0.9286, 0.7619, 0.990, 238.4],
    ["Random Forest",       0.7338, 0.7355, 0.7440, 0.9733, 0.8221, 0.2258, 0.996, 0.9437, 0.7000, 0.977, 171.1],
    ["Naive Bayes",         0.7289, 0.6930, 0.6983, 0.9650, 0.9816, 0.1613, 0.976, 0.7729, 0.4167, 0.987, 61.3],
    ["Complement NB",       0.6602, 0.6340, 0.6358, 0.9650, 0.9877, 0.0323, 0.977, 0.7667, 0.2500, 0.985, 129.0],
], columns=["Model", "CV F1", "Test F1-macro", "F1 w/o ambiguous", "Accuracy",
            "Recall neg", "Recall neutral", "Recall pos",
            "Prec neg", "Prec neutral", "Prec pos", "Training time (s)"])

# ✅ Sumber: output bandingmodellain.py — RINGKASAN (CSV: hasil_sampling_model_lain.csv)
# Label strategi dibuat sama dengan CSV: "Tanpa penanganan", "Class weight", "Undersampling", "Oversampling"
SAMPLING_CSV = """Model,Strategy,CV F1-macro,Test F1-macro,Recall Negative,Recall Neutral,Accuracy
Naive Bayes,Tanpa penanganan,0.6993,0.6902,0.9571,0.0968,0.9750
Naive Bayes,Class weight,0.7576,0.7546,0.9939,0.4516,0.9597
Naive Bayes,Undersampling,0.7257,0.6925,0.9816,0.5806,0.9304
Naive Bayes,Oversampling,0.7742,0.7713,0.9877,0.4516,0.9654
Complement NB,Tanpa penanganan,0.7184,0.6942,0.9939,0.1935,0.9584
Complement NB,Undersampling,0.7256,0.6981,0.9816,0.6129,0.9326
Complement NB,Oversampling,0.7665,0.7414,0.9939,0.4839,0.9558
Logistic Regression,Tanpa penanganan,0.7916,0.8451,0.9448,0.4516,0.9847
Logistic Regression,Class weight,0.8162,0.8599,0.9755,0.7742,0.9816
Logistic Regression,Undersampling,0.7125,0.6870,0.9632,0.9032,0.9081
Logistic Regression,Oversampling,0.8137,0.8525,0.9755,0.7742,0.9807
Random Forest,Tanpa penanganan,0.7409,0.7421,0.9018,0.2581,0.9720
Random Forest,Class weight,0.7830,0.7723,0.8405,0.6452,0.9645
Random Forest,Undersampling,0.6975,0.6718,0.8650,0.9032,0.9063
Random Forest,Oversampling,0.7940,0.7950,0.8466,0.6452,0.9689
SVM,Tanpa penanganan,0.8063,0.8476,0.9448,0.5161,0.9838
SVM,Class weight,0.8358,0.8417,0.9509,0.7742,0.9790
SVM,Undersampling,0.7083,0.6737,0.9509,0.9032,0.8962
SVM,Oversampling,0.8395,0.8406,0.9448,0.7742,0.9785
"""

# ✅ Sumber: output cv_berulang.py — RINGKASAN 25 lipatan
CV_REPEATED = pd.DataFrame([
    ["Tanpa penanganan", 0.7978, 0.0194, 0.8821, 0.0201, 0.4205, 0.0526, 0.9510, 0.0048],
    ["Class weight",     0.8259, 0.0155, 0.8837, 0.0195, 0.6506, 0.0534, 0.9520, 0.0049],
    ["Undersampling",    0.7008, 0.0102, 0.8910, 0.0176, 0.8877, 0.0349, 0.8542, 0.0105],
    ["Oversampling",     0.8266, 0.0152, 0.8841, 0.0210, 0.6579, 0.0542, 0.9520, 0.0049],
], columns=["Strategi", "f1_macro", "f1_std", "rec_neg", "rec_neg_std",
            "rec_net", "rec_net_std", "acc", "acc_std"])

# ✅ Sumber: output cv_berulang.py — UJI BERPASANGAN
CV_PAIRED = pd.DataFrame([
    ["f1_macro", "Tanpa penanganan - Class weight", -0.0281, -0.0511, -0.0051, 0.0187, 0.0562, 0.0000, "SETARA"],
    ["f1_macro", "Tanpa penanganan - Undersampling", 0.0970, 0.0712, 0.1228, 0.0000, 0.0000, 0.0000, "Tanpa penanganan lebih baik"],
    ["f1_macro", "Tanpa penanganan - Oversampling", -0.0288, -0.0526, -0.0050, 0.0197, 0.0562, 0.0000, "SETARA"],
    ["f1_macro", "Class weight - Undersampling", 0.1251, 0.1032, 0.1470, 0.0000, 0.0000, 0.0000, "Class weight lebih baik"],
    ["f1_macro", "Class weight - Oversampling", -0.0007, -0.0045, 0.0031, 0.7004, 0.7004, 0.2015, "SETARA"],
    ["f1_macro", "Undersampling - Oversampling", -0.1258, -0.1471, -0.1045, 0.0000, 0.0000, 0.0000, "Oversampling lebih baik"],
    ["rec_neg", "Tanpa penanganan - Class weight", -0.0016, -0.0139, 0.0108, 0.7963, 1.0000, 0.5057, "SETARA"],
    ["rec_neg", "Tanpa penanganan - Undersampling", -0.0089, -0.0351, 0.0173, 0.4892, 1.0000, 0.0674, "SETARA"],
    ["rec_neg", "Tanpa penanganan - Oversampling", -0.0021, -0.0157, 0.0116, 0.7579, 1.0000, 0.3507, "SETARA"],
    ["rec_neg", "Class weight - Undersampling", -0.0073, -0.0310, 0.0163, 0.5276, 1.0000, 0.0952, "SETARA"],
    ["rec_neg", "Class weight - Oversampling", -0.0005, -0.0065, 0.0055, 0.8655, 1.0000, 0.3942, "SETARA"],
    ["rec_neg", "Undersampling - Oversampling", 0.0068, -0.0187, 0.0324, 0.5847, 1.0000, 0.1672, "SETARA"],
    ["rec_net", "Tanpa penanganan - Class weight", -0.2301, -0.2971, -0.1631, 0.0000, 0.0000, 0.0000, "Class weight lebih baik"],
    ["rec_net", "Tanpa penanganan - Undersampling", -0.4672, -0.5276, -0.4067, 0.0000, 0.0000, 0.0000, "Undersampling lebih baik"],
    ["rec_net", "Tanpa penanganan - Oversampling", -0.2374, -0.3064, -0.1685, 0.0000, 0.0000, 0.0000, "Oversampling lebih baik"],
    ["rec_net", "Class weight - Undersampling", -0.2371, -0.3033, -0.1708, 0.0000, 0.0000, 0.0000, "Undersampling lebih baik"],
    ["rec_net", "Class weight - Oversampling", -0.0073, -0.0253, 0.0106, 0.4072, 0.4072, 0.0173, "SETARA"],
    ["rec_net", "Undersampling - Oversampling", 0.2297, 0.1622, 0.2972, 0.0000, 0.0000, 0.0000, "Undersampling lebih baik"],
], columns=["Metrik", "Perbandingan", "Selisih", "CI95_bawah", "CI95_atas",
            "p_NadeauBengio", "p_Holm", "p_Wilcoxon", "Vonis"])

# ✅ Sumber: output cv_berulang.py — DATA UJI
CV_TEST = pd.DataFrame([
    ["Tanpa penanganan", 0.8476, "[0.784, 0.893]", 0.9448, "[0.907, 0.977]", 0.5161, 0.9838],
    ["Class weight",     0.8417, "[0.796, 0.886]", 0.9509, "[0.915, 0.982]", 0.7742, 0.9790],
    ["Undersampling",    0.6737, "[0.648, 0.702]", 0.9509, "[0.913, 0.981]", 0.9032, 0.8962],
    ["Oversampling",     0.8406, "[0.795, 0.885]", 0.9448, "[0.906, 0.979]", 0.7742, 0.9785],
], columns=["Strategi", "F1-macro", "CI95_F1", "Recall_neg", "CI95_RecNeg", "Recall_net", "Accuracy"])


# ------------------------------------------------------------------ 1. tables
def bagian_tabel():
    print("[TABLES]")
    h = HASIL_BANDINGKAN.copy()
    t1 = h.sort_values("Test F1-macro", ascending=False).reset_index(drop=True)
    t1.to_csv(os.path.join(OUT, "tabel1_perbandingan_model.csv"), index=False)
    tabel_png(t1.round(3), "tabel1_perbandingan_model.png",
              "Table 1. Comparison of five models on the test set", lebar=15)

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

    # Per-class F1 dari precision & recall
    pk = []
    for _, r in h.iterrows():
        for k, (p, rc) in {
            "Negative": (r["Prec neg"], r["Recall neg"]),
            "Neutral":  (r["Prec neutral"], r["Recall neutral"]),
            "Positive": (r["Prec pos"], r["Recall pos"])
        }.items():
            pk.append((r["Model"], k, 2 * p * rc / (p + rc) if p + rc else 0))
    pk = pd.DataFrame(pk, columns=["Model", "Class", "F1"])
    fig, ax = plt.subplots(figsize=(9, 4.8))
    sns.barplot(data=pk, x="Model", y="F1", hue="Class",
                hue_order=LABELS_EN, palette=WARNA_EN, ax=ax)
    ax.set_title("Per-class F1 (computed from precision & recall)")
    ax.set_ylim(0, 1.05)
    ax.tick_params(axis="x", rotation=20)
    for tick in ax.get_xticklabels(): tick.set_ha("right")
    ax.legend(title="Class", bbox_to_anchor=(1.02, 1), loc="upper left")
    simpan(fig, "grafik2_f1_per_kelas.png")

    # ============ TABEL STRATEGI SAMPLING ============
    s = pd.read_csv(io.StringIO(SAMPLING_CSV))
    urut = ["Tanpa penanganan", "Class weight", "Undersampling", "Oversampling"]
    mdl = ["SVM", "Logistic Regression", "Random Forest", "Naive Bayes", "Complement NB"]

    def pivot(kol):
        return s.pivot(index="Model", columns="Strategy", values=kol)\
                .reindex(index=mdl, columns=urut)

    p = pivot("Test F1-macro")
    tp = p.copy().round(4).astype(object)
    tp["Best"] = p.idxmax(axis=1)
    tp.insert(0, "Model", tp.index)
    tp = tp.reset_index(drop=True).fillna("n/a")
    tabel_png(tp, "tabel3_strategi_f1.png",
              "Table 3a. Test-set F1-macro by imbalance-handling strategy", lebar=12)

    for kol, jd, cm, fn in [
        ("Test F1-macro", "Test F1-macro", "YlGnBu", "F1-macro_uji"),
        ("Recall Negative", "Test negative recall", "YlOrRd", "Recall_negatif_uji"),
        ("Recall Neutral", "Test neutral recall", "PuBuGn", "Recall_netral_uji")
    ]:
        pv = pivot(kol)
        fig, ax = plt.subplots(figsize=(8.5, 5))
        sns.heatmap(pv, annot=True, fmt=".3f", cmap=cm, cbar=True, ax=ax,
                    linewidths=.5, mask=pv.isna(), vmin=0, vmax=1,
                    annot_kws={"fontsize": 10})
        for i_, m_ in enumerate(pv.index):
            for j_, st_ in enumerate(pv.columns):
                if pd.isna(pv.loc[m_, st_]):
                    ax.text(j_ + .5, i_ + .5, "n/a", ha="center", va="center", color="gray")
        ax.set_title(f"Strategy × model — {jd}")
        ax.set_xlabel(""); ax.set_ylabel("")
        ax.tick_params(axis="x", rotation=20)
        for tick in ax.get_xticklabels(): tick.set_ha("right")
        ax.tick_params(axis="y", rotation=0)
        simpan(fig, f"tabel3_heatmap_{fn}.png")

    # Delta vs no handling
    base = pivot("Test F1-macro")["Tanpa penanganan"]
    sel = pd.DataFrame({st: pivot("Test F1-macro")[st] - base for st in urut[1:]}).round(4)
    fig, ax = plt.subplots(figsize=(9, 4.8))
    sel.plot(kind="bar", ax=ax, color=["#5b9bd5", "#c0504d", "#70ad47"])
    ax.axhline(0, color="k", lw=.8)
    ax.set_title("Change in test F1-macro vs. 'Tanpa penanganan'")
    ax.set_ylabel("F1-macro difference")
    ax.tick_params(axis="x", rotation=20)
    for tick in ax.get_xticklabels(): tick.set_ha("right")
    ax.legend(title="Strategy", bbox_to_anchor=(1.02, 1), loc="upper left")
    simpan(fig, "grafik3_efek_strategi.png")

    # ============ TABEL CV BERULANG (cv_berulang.py) ============
    cv = CV_REPEATED.copy()
    cv.to_csv(os.path.join(OUT, "tabel4_cv_berulang.csv"), index=False)

    fig, ax = plt.subplots(figsize=(9, 4.8))
    x = np.arange(len(cv))
    ax.bar(x - 0.2, cv["f1_macro"], 0.4, yerr=cv["f1_std"], label="F1-macro", color="#3b6ea5", capsize=4)
    ax.bar(x + 0.2, cv["rec_net"], 0.4, yerr=cv["rec_net_std"], label="Recall netral", color="#e08e0b", capsize=4)
    ax.set_xticks(x); ax.set_xticklabels(cv["Strategi"], rotation=15)
    ax.set_title("Repeated 5-fold × 5 CV (SVM): mean ± std over 25 folds")
    ax.set_ylim(0, 1.05); ax.set_ylabel("score")
    ax.legend()
    simpan(fig, "grafik4_cv_berulang.png")

    # ============ TABEL UJI BERPASANGAN ============
    pr = CV_PAIRED.copy()
    pr.to_csv(os.path.join(OUT, "tabel5_uji_berpasangan.csv"), index=False)

    for met, cmap_, fn in [("f1_macro", "RdBu_r", "f1_macro"),
                            ("rec_neg", "RdBu_r", "rec_neg"),
                            ("rec_net", "RdBu_r", "rec_net")]:
        sub = pr[pr["Metrik"] == met].copy()
        # matriks selisih (simetris) untuk heatmap
        all_st = urut
        M = pd.DataFrame(0.0, index=all_st, columns=all_st)
        for _, r in sub.iterrows():
            a, b = [s.strip() for s in r["Perbandingan"].split(" - ")]
            M.loc[a, b] = r["Selisih"]
            M.loc[b, a] = -r["Selisih"]
        fig, ax = plt.subplots(figsize=(7, 5.2))
        sns.heatmap(M, annot=True, fmt="+.3f", cmap=cmap_, center=0, ax=ax,
                    linewidths=.5, annot_kws={"fontsize": 10}, cbar_kws={"label": "selisih"})
        ax.set_title(f"Paired test — {met} (positive = row > column)")
        ax.tick_params(axis="x", rotation=15)
        for tick in ax.get_xticklabels(): tick.set_ha("right")
        ax.tick_params(axis="y", rotation=0)
        simpan(fig, f"tabel5_heatmap_{fn}.png")

    # ============ TABEL UJI AKHIR (sekali di test) ============
    tv = CV_TEST.copy()
    tv.to_csv(os.path.join(OUT, "tabel6_uji_akhir.csv"), index=False)
    tabel_png(tv, "tabel6_uji_akhir.png",
              "Table 6. Single evaluation on held-out test set (SVM)", lebar=13)


# ------------------------------------------------------------------ 2. CM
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

def muat_latih_uji_model():
    """Muat data latih & uji. Menggunakan file yang SAMA dengan bandingkanmodel.py"""
    tr = pd.read_csv("train_fixed.csv")
    te = pd.read_csv("test2_final_no_dup.csv")  # ✅ konsisten dengan baca_data()
    tr["y"] = tr["label_final"].astype(str).str.lower().str.strip()
    tr = tr[tr["y"].isin(LABELS)]
    if "ada_di_uji" in tr:
        tr = tr[~tr["ada_di_uji"].astype(str).str.lower().eq("true")]
    if "perlu_cek" in tr:
        tr = tr[tr["perlu_cek"].isna()]
    te["y"] = te["label"].astype(str).str.lower().str.strip()
    te = te[~te["text"].astype(str).str.contains(r"\[UJI SISTEM\]", regex=True)]
    tr["x"] = tr["teks"].map(bersihkan_bm)
    te["x"] = te["text"].map(bersihkan_bm)
    tr = tr[tr["x"] != ""]
    return tr.reset_index(drop=True), te.reset_index(drop=True)

def bagian_cm():
    print("[CONFUSION MATRIX] training 5 models ...")
    from sklearn.pipeline import Pipeline, FeatureUnion
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.naive_bayes import MultinomialNB, ComplementNB
    from sklearn.linear_model import LogisticRegression
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.svm import SVC
    from sklearn.metrics import confusion_matrix, f1_score, recall_score

    tr, te = muat_latih_uji_model()

    # ✅ class_weight HARUS KONSISTEN dengan bandingkanmodel.py
    # Di bandingkanmodel.py, class_weight tidak diset eksplisit untuk semua model
    # (default None). Sehingga reproduksi harus tanpa class_weight.
    M = {
        "SVM": SVC(kernel="linear", C=10, random_state=42),
        "Logistic Regression": LogisticRegression(C=10, max_iter=2000, random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=200, max_depth=50,
                                                random_state=42, n_jobs=-1),
        "Naive Bayes": MultinomialNB(alpha=0.1),
        "Complement NB": ComplementNB(alpha=0.5),
    }

    LOG = HASIL_BANDINGKAN.set_index("Model")
    cms, pred, cek = {}, te[["rs_name", "rating", "text", "y"]].copy(), []
    for nm, clf in M.items():
        pr = Pipeline([
            ("tfidf", FeatureUnion([
                ("word", TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_df=0.95,
                                         sublinear_tf=True, max_features=30000)),
                ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3,
                                         sublinear_tf=True, max_features=30000)),
            ])),
            ("clf", clf)
        ]).fit(tr["x"], tr["y"]).predict(te["x"])

        pred[nm] = pr
        cms[nm] = confusion_matrix(te["y"], pr, labels=LABELS)
        rn = recall_score(te["y"], pr, labels=LABELS, average=None)
        cek.append((
            nm,
            round(f1_score(te["y"], pr, average="macro"), 4),
            LOG.loc[nm, "Test F1-macro"],
            round(rn[0], 3),
            LOG.loc[nm, "Recall neg"],
            round(rn[1], 3),
            LOG.loc[nm, "Recall neutral"],
        ))
        print(f"  {nm:20s} F1 {cek[-1][1]:.4f} (log {cek[-1][2]:.4f}) | "
              f"recall neg {cek[-1][3]} (log {cek[-1][4]}) | "
              f"neutral {cek[-1][5]} (log {cek[-1][6]})")

    pred.to_csv(os.path.join(OUT, "prediksi_5model.csv"), index=False, encoding="utf-8-sig")
    pd.DataFrame(cek, columns=["Model", "F1 reproduced", "F1 log",
                                "Neg recall reproduced", "Neg recall log",
                                "Neutral recall reproduced", "Neutral recall log"])\
        .to_csv(os.path.join(OUT, "cek_reproduksi_vs_log.csv"), index=False)

    rows = []
    for nm, cm in cms.items():
        for i, a in enumerate(LABELS):
            for j, b in enumerate(LABELS):
                rows.append((nm, EN[a], EN[b], int(cm[i, j])))
    pd.DataFrame(rows, columns=["Model", "True label", "Predicted", "Count"])\
        .to_csv(os.path.join(OUT, "confusion_matrix_5model.csv"), index=False)

    for nm, cm in cms.items():
        pct = cm / cm.sum(axis=1, keepdims=True)
        ann = np.array([[f"{cm[i, j]}\n({pct[i, j] * 100:.1f}%)" for j in range(3)] for i in range(3)])
        fig, ax = plt.subplots(figsize=(5.6, 4.8))
        sns.heatmap(pct, annot=ann, fmt="", cmap="Blues", vmin=0, vmax=1, cbar=True,
                    ax=ax, xticklabels=LABELS_EN, yticklabels=LABELS_EN,
                    linewidths=.5, annot_kws={"fontsize": 11})
        ax.set_title(f"Confusion matrix — {nm}", fontweight="bold")
        ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
        simpan(fig, f"cm_{nm.lower().replace(' ', '_')}.png")

    return tr, te, pred


# ------------------------------------------------------------------ 4. EDA
def ringkas(d):
    return pd.Series({
        "Number of reviews": len(d),
        "Unique texts": d["teks_bersih"].str.lower().nunique(),
        "Duplicates (%)": round(100 * d["teks_bersih"].str.lower().duplicated().mean(), 1),
        "Mean words": round(d["n_kata"].mean(), 1),
        "Median words": d["n_kata"].median(),
        "Reviews <=3 words (%)": round(100 * (d["n_kata"] <= 3).mean(), 1),
        "Contains emoji (%)": round(100 * d["ada_emoji"].mean(), 1),
        "Mean rating": round(d["rating"].mean(), 2),
        "Number of hospitals": d["rs"].nunique(),
        "Ambiguous labels (%)": round(100 * d["perlu_cek"].mean(), 2),
        "Period": f"{d['tanggal'].min():%Y-%m} to {d['tanggal'].max():%Y-%m}",
    })

def eda_satu(d, nama, tag):
    fig, ax = plt.subplots(figsize=(6.2, 4.6))
    c = d["label"].value_counts().reindex(LABELS)
    ax.bar([EN[k] for k in c.index], c.values, color=[WARNA[k] for k in c.index])
    ax.set_title(f"Label distribution — {nama}")
    ax.set_ylabel("number of reviews")
    for i, v in enumerate(c.values):
        ax.text(i, v, f"{v}\n({100 * v / c.sum():.1f}%)", ha="center", va="bottom", fontsize=9)
    ax.set_ylim(0, c.max() * 1.22)
    simpan(fig, f"eda_{tag}_distribusi_label.png")

    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    rt = (pd.crosstab(d["label"], d["rating"], normalize="index").reindex(LABELS) * 100)
    rt.index = [EN[k] for k in rt.index]
    rt.plot(kind="bar", stacked=True, ax=ax, colormap="RdYlGn")
    ax.set_title(f"Rating composition per label (%) — {nama}")
    ax.set_xlabel(""); ax.tick_params(axis="x", rotation=0)
    ax.legend(title="Rating", bbox_to_anchor=(1.02, 1), loc="upper left", ncol=1, fontsize=8)
    simpan(fig, f"eda_{tag}_rating_per_label.png")

    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    sns.boxplot(data=d, x="label_en", y="n_kata", order=LABELS_EN,
                palette=WARNA_EN, ax=ax, showfliers=False)
    ax.set_title(f"Review length (word count) per label — {nama}")
    ax.set_xlabel(""); ax.set_ylabel("word count")
    simpan(fig, f"eda_{tag}_panjang_ulasan.png")

    rs = d.groupby("rs").agg(n=("label", "size"),
                             neg=("label", lambda s: (s == "negatif").mean() * 100))\
          .sort_values("n", ascending=False).head(10)
    fig, ax = plt.subplots(figsize=(9, 4.8))
    ax.barh(rs.index[::-1], rs["n"][::-1], color="#5b8db8")
    for y_, (n, ng) in enumerate(zip(rs["n"][::-1], rs["neg"][::-1])):
        ax.text(n, y_, f" {n} ({ng:.0f}% neg)", va="center", fontsize=8)
    ax.set_title(f"Top 10 hospitals by review count — {nama}")
    ax.set_xlabel("number of reviews")
    ax.set_xlim(0, rs["n"].max() * 1.4)
    for tick in ax.get_yticklabels(): tick.set_fontsize(9)
    simpan(fig, f"eda_{tag}_top10_rs.png")

    t = d.dropna(subset=["tanggal"]).copy()
    if len(t):
        per = "Y" if t["tanggal"].dt.year.nunique() > 2 else "M"
        t["periode"] = t["tanggal"].dt.to_period(per).astype(str)
        tt = pd.crosstab(t["periode"], t["label"]).reindex(columns=LABELS)
        tt.columns = LABELS_EN
        fig, ax = plt.subplots(figsize=(10, 4.6))
        tt.plot(ax=ax, marker="o", color=[WARNA[k] for k in LABELS])
        ax.set_title(f"Number of reviews per period — {nama}")
        ax.set_xlabel(""); ax.tick_params(axis="x", rotation=45)
        for tick in ax.get_xticklabels(): tick.set_ha("right")
        ax.legend(title="Label", bbox_to_anchor=(1.02, 1), loc="upper left")
        simpan(fig, f"eda_{tag}_per_periode.png")

    fig, ax = plt.subplots(figsize=(10, 5.2))
    ax.axis("off")
    ax.set_title(f"Dominant words per label — {nama}", fontweight="bold")
    cnt = {k: Counter(w for s in d.loc[d["label"] == k, "teks"] for w in kata_bersih(s)).most_common(8)
           for k in LABELS}
    txt = "\n\n".join(f"{EN[k].upper()}: " + ", ".join(f"{w} ({n})" for w, n in v)
                      for k, v in cnt.items())
    ax.text(0.02, 0.98, txt, va="top", fontsize=10, wrap=True)
    simpan(fig, f"eda_{tag}_kata_dominan.png")

def kata_teratas(d, tag, fname, n=12):
    for k in LABELS:
        c = Counter(w for s in d.loc[d["label"] == k, "teks"] for w in kata_bersih(s)).most_common(n)[::-1]
        if not c: continue
        fig, ax = plt.subplots(figsize=(7.5, 4.8))
        ax.barh([w for w, _ in c], [v for _, v in c], color=WARNA[k])
        ax.set_title(f"Top {n} words — {EN[k]} — {tag} (n={int((d['label'] == k).sum())})")
        ax.set_xlabel("frequency")
        for y_, v in enumerate([v for _, v in c]):
            ax.text(v, y_, f" {v}", va="center", fontsize=8)
        ax.set_xlim(0, max(v for _, v in c) * 1.15)
        simpan(fig, f"kata_teratas_{fname}_{k}.png")

def bagian_eda(d):
    print("[EDA train & test]")
    la, uj = d[d["data"] == "Train"], d[d["data"] == "Test"]
    eda_satu(la, "Training Data", "latih")
    eda_satu(uj, "Test Data", "uji")
    kata_teratas(la, "Training Data", "data_latih")
    kata_teratas(uj, "Test Data", "data_uji")

    r = pd.DataFrame({"Training data": ringkas(la),
                      "Test data": ringkas(uj),
                      "Combined": ringkas(d)})
    r.to_csv(os.path.join(OUT, "eda_statistik_ringkas.csv"))
    tabel_png(r.reset_index().rename(columns={"index": "Statistic"}),
              "eda_statistik_ringkas.png", "Dataset summary statistics", lebar=9)

    fig, ax = plt.subplots(figsize=(6.5, 4.6))
    p = pd.crosstab(d["data"], d["label"], normalize="index")[LABELS] * 100
    p.columns = LABELS_EN
    p.plot(kind="bar", stacked=True, ax=ax, color=[WARNA[k] for k in LABELS])
    ax.set_title("Label proportion: train vs. test (%)")
    ax.set_xlabel(""); ax.tick_params(axis="x", rotation=0)
    ax.legend(title="Label", bbox_to_anchor=(1.02, 1), loc="upper left")
    simpan(fig, "eda_banding_proporsi_label.png")

    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    for k, c in {"Train": "#3b6ea5", "Test": "#e08e0b"}.items():
        vals = np.log1p(d.loc[d["data"] == k, "n_kata"])
        if len(vals) > 1: sns.kdeplot(vals, ax=ax, label=k, color=c, fill=True, alpha=.25)
    ax.set_title("Review length distribution (log1p word count)")
    ax.set_xlabel("log(1 + word count)"); ax.legend(title="Data")
    simpan(fig, "eda_banding_panjang_ulasan.png")

    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    rr = pd.crosstab(d["data"], d["rating"], normalize="index") * 100
    rr.plot(kind="bar", ax=ax, colormap="RdYlGn")
    ax.set_title("Rating proportion: train vs. test (%)")
    ax.set_xlabel(""); ax.tick_params(axis="x", rotation=0)
    ax.legend(title="Rating", bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=8)
    simpan(fig, "eda_banding_proporsi_rating.png")

    vl = Counter(w for s in la["teks"] for w in kata_bersih(s))
    vu = Counter(w for s in uj["teks"] for w in kata_bersih(s))
    tok_u = sum(vu.values()) or 1
    oov = sum(c for w, c in vu.items() if w not in vl) / tok_u * 100
    jac = len(set(vl) & set(vu)) / len(set(vl) | set(vu)) * 100
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    ax.axis("off")
    ax.set_title("Vocabulary similarity: train vs. test", fontweight="bold")
    ax.text(0.02, 0.85,
            f"Train vocabulary : {len(vl):,} words\n"
            f"Test vocabulary  : {len(vu):,} words\n"
            f"Overlap (Jaccard): {jac:.1f}%\n"
            f"Test tokens not in train: {oov:.1f}%",
            fontsize=12, va="top", family="monospace")
    simpan(fig, "eda_banding_kosakata.png")

    # (1) Negative proportion per hospital
    agg_rs = d.groupby("rs").agg(total=("label", "size"),
                                  neg=("label", lambda x: (x == "negatif").sum())).reset_index()
    agg_rs = agg_rs[agg_rs["total"] >= 10]
    agg_rs["pct"] = (agg_rs["neg"] / agg_rs["total"]) * 100
    agg_rs = agg_rs.sort_values("pct", ascending=False)
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.barh(agg_rs["rs"][::-1], agg_rs["pct"][::-1], color="#d9534f")
    ax.set_title("Proportion of Negative Reviews per Hospital (Min. 10 Reviews)",
                 fontweight="bold")
    ax.set_xlabel("Negative Review Percentage (%)")
    for y_, v in enumerate(agg_rs["pct"][::-1]):
        ax.text(v + 0.5, y_, f"{v:.1f}%", va="center", fontsize=9)
    ax.set_xlim(0, max(agg_rs["pct"]) * 1.15)
    for tick in ax.get_yticklabels(): tick.set_fontsize(9)
    simpan(fig, "eda_proporsi_negatif_per_rs.png")

    # (2) Map
    try:
        import contextily as ctx
        from pyproj import Transformer
        rs_dom = d.dropna(subset=["lat", "lon"]).groupby("rs").agg(
            lat=("lat", "first"), lon=("lon", "first"),
            dom=("label", lambda x: x.value_counts().idxmax())).reset_index()
        if not rs_dom.empty:
            fig, ax = plt.subplots(figsize=(12, 9))
            transformer = Transformer.from_crs("EPSG:4326", "EPSG:3857", always_xy=True)
            x, y = transformer.transform(rs_dom["lon"].values, rs_dom["lat"].values)
            colors = rs_dom["dom"].map(WARNA)
            ax.scatter(x, y, c=colors, s=200, alpha=0.9,
                       edgecolors="white", linewidth=1.5, zorder=2)
            ctx.add_basemap(ax, source=ctx.providers.OpenStreetMap.Mapnik, zoom=11)
            handles = [mpatches.Patch(color=WARNA[k], label=f"Dominant {EN[k]}") for k in LABELS]
            ax.legend(handles=handles, loc="upper right", fontsize=10, framealpha=0.9)
            ax.set_title("Hospital Sentiment Distribution Map in Banyumas Regency",
                         fontweight="bold", pad=15)
            ax.set_axis_off()
            simpan(fig, "eda_peta_sebaran_rs.png")
    except Exception as e:
        print(f"  -> [MAP SKIPPED] {e}")

    t = d.dropna(subset=["tanggal"]).copy()
    if len(t):
        t["tahun"] = t["tanggal"].dt.year
        per_tahun = t.groupby("tahun").size()
        fig, ax = plt.subplots(figsize=(8, 4.6))
        per_tahun.plot(kind="bar", color="#5b8db8", ax=ax)
        ax.set_title("Number of Reviews per Year")
        ax.set_xlabel("Year"); ax.set_ylabel("Number of Reviews")
        ax.tick_params(axis="x", rotation=0)
        for i, v in enumerate(per_tahun.values):
            ax.text(i, v, f" {v}", ha="center", va="bottom", fontsize=9)
        simpan(fig, "eda_jumlah_ulasan_per_tahun.png")

    # (3) Overall distribution
    fig, ax = plt.subplots(figsize=(8, 5))
    c = d["label"].value_counts().reindex(LABELS)
    bars = ax.bar([EN[k] for k in c.index], c.values,
                  color=[WARNA[k] for k in c.index], edgecolor='white', linewidth=1.5)
    for bar, val in zip(bars, c.values):
        pct = 100 * val / c.sum()
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                f"{val:,}\n({pct:.1f}%)", ha='center', va='bottom',
                fontsize=11, fontweight='bold')
    ax.set_title(f"Overall Sentiment Distribution (N={len(d):,})",
                 fontsize=14, fontweight="bold", pad=15)
    ax.set_xlabel("Sentiment Class", fontsize=12)
    ax.set_ylabel("Number of Reviews", fontsize=12)
    ax.set_ylim(0, c.max() * 1.18)
    ax.tick_params(axis="x", labelsize=12)
    simpan(fig, "eda_distribusi_sentimen_keseluruhan.png")

    # (4) Bigrams
    from sklearn.feature_extraction.text import CountVectorizer
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    for ax, k in zip(axes, LABELS):
        texts = d[d["label"] == k]["teks_bersih"]
        if len(texts) > 0:
            vec = CountVectorizer(ngram_range=(2, 2), stop_words=list(STOP),
                                  max_features=10).fit(texts)
            bag_of_words = vec.transform(texts)
            sum_words = bag_of_words.sum(axis=0)
            words_freq = [(word, sum_words[0, idx])
                          for word, idx in vec.vocabulary_.items()]
            words_freq = sorted(words_freq, key=lambda x: x[1], reverse=True)
            x_val = [x[0] for x in words_freq][::-1]
            y_val = [x[1] for x in words_freq][::-1]
            ax.barh(x_val, y_val, color=WARNA[k])
            ax.set_title(f"Top 10 Two-Word Phrases - {EN[k]}", fontweight="bold")
    simpan(fig, "eda_top_bigrams_per_sentimen.png")

    # (5) Weekday
    if len(t):
        t["hari"] = t["tanggal"].dt.day_name()
        hari_urut = ["Monday", "Tuesday", "Wednesday", "Thursday",
                     "Friday", "Saturday", "Sunday"]
        fig, ax = plt.subplots(figsize=(9, 4.6))
        ct = pd.crosstab(t["hari"], t["label"]).reindex(hari_urut).reindex(columns=LABELS)
        ct.columns = LABELS_EN
        ct.plot(kind="bar", ax=ax, color=[WARNA[k] for k in LABELS], edgecolor="white")
        ax.set_title("Sentiment Distribution by Day of the Week", fontweight="bold")
        ax.set_xlabel(""); ax.tick_params(axis="x", rotation=0)
        ax.legend(title="Sentiment", bbox_to_anchor=(1.02, 1), loc="upper left")
        simpan(fig, "eda_sentimen_per_hari.png")

    # (6) Rating distribution
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    rating_counts = d["rating"].value_counts().sort_index()
    colors = ["#d9534f", "#e67e73", "#f0ad4e", "#95c77f", "#5cb85c"]
    bars = ax.bar(rating_counts.index, rating_counts.values,
                  color=colors, edgecolor="white")
    ax.set_title("Patient Rating Distribution (1-5 Stars)", fontweight="bold")
    ax.set_xlabel("Rating"); ax.set_ylabel("Number of Reviews")
    ax.set_xticks([1, 2, 3, 4, 5])
    for bar in bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height + rating_counts.max()*0.02,
                f'{int(height):,}', ha='center', va='bottom', fontsize=10)
    simpan(fig, "eda_distribusi_rating_asli.png")

    # (7) Violin
    fig, ax = plt.subplots(figsize=(9, 5))
    d_plot = d[d["n_kata"] <= 100]
    sns.violinplot(data=d_plot, x="rating", y="n_kata", palette="RdYlGn", ax=ax, cut=0)
    ax.set_title("Review Length Distribution by Rating", fontweight="bold")
    ax.set_xlabel("Rating (Stars)"); ax.set_ylabel("Word Count")
    simpan(fig, "eda_panjang_ulasan_vs_rating.png")


# ------------------------------------------------------------------ 5. wordcloud
def bagian_wordcloud(d):
    print("[Combined EDA + wordcloud]")
    from wordcloud import WordCloud

    fig, ax = plt.subplots(figsize=(6, 5))
    c = d["label"].value_counts().reindex(LABELS)
    ax.pie(c.values,
           labels=[f"{EN[k]}\n{v:,} ({100 * v / c.sum():.1f}%)" for k, v in c.items()],
           colors=[WARNA[k] for k in c.index],
           wedgeprops=dict(width=.45), startangle=90)
    ax.set_title(f"Label distribution (N={len(d):,})")
    simpan(fig, "gabungan_pie_label.png")

    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    rr = (pd.crosstab(d["label"], d["rating"], normalize="index").reindex(LABELS) * 100)
    rr.index = LABELS_EN
    rr.plot(kind="bar", stacked=True, ax=ax, colormap="RdYlGn")
    ax.set_title("Rating per label (%) — combined")
    ax.set_xlabel(""); ax.tick_params(axis="x", rotation=0)
    ax.legend(title="Rating", bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=8)
    simpan(fig, "gabungan_rating_per_label.png")

    fig, ax = plt.subplots(figsize=(8, 4.6))
    sns.histplot(data=d[d["n_kata"] <= 60], x="n_kata", hue="label_en",
                 hue_order=LABELS_EN, palette=WARNA_EN, bins=30, element="step", ax=ax)
    ax.set_title("Review length (<= 60 words) — combined")
    ax.set_xlabel("word count")
    simpan(fig, "gabungan_panjang_ulasan.png")

    def wc(freq, cmap):
        return WordCloud(width=1100, height=620, background_color="white",
                         colormap=cmap, max_words=120, prefer_horizontal=.95,
                         random_state=42, collocations=False).generate_from_frequencies(freq)

    frek = {None: Counter(w for s in d["teks"] for w in kata_bersih(s))}
    for k in LABELS:
        frek[k] = Counter(w for s in d.loc[d["label"] == k, "teks"] for w in kata_bersih(s))

    fig, ax = plt.subplots(figsize=(11, 6.2))
    ax.imshow(wc(frek[None], "viridis"))
    ax.axis("off")
    ax.set_title(f"Wordcloud of all reviews (N={len(d):,})", fontweight="bold")
    simpan(fig, "wordcloud_semua.png")

    for k, cm in [("positif", "Greens"), ("negatif", "Reds"), ("netral", "Oranges")]:
        fig, ax = plt.subplots(figsize=(11, 6.2))
        ax.imshow(wc(frek[k], cm))
        ax.axis("off")
        ax.set_title(f"Wordcloud — {EN[k]} (n={int((d['label'] == k).sum()):,})",
                     fontweight="bold")
        simpan(fig, f"wordcloud_{k}.png")

    tot = {k: sum(frek[k].values()) for k in LABELS}
    for k in LABELS:
        sk = {}
        for w, n in frek[k].items():
            if n >= 8:
                denom = sum(tot[o] for o in LABELS if o != k) or 1
                lain = sum(frek[o].get(w, 0) for o in LABELS if o != k) / denom
                sk[w] = (n / tot[k]) / (lain + 1e-6) if lain > 0 else (n / tot[k]) / 1e-5
        top = sorted(sk.items(), key=lambda x: -x[1])[:12][::-1]
        if not top: continue
        fig, ax = plt.subplots(figsize=(7.5, 4.8))
        ax.barh([w for w, _ in top], [v for _, v in top], color=WARNA[k])
        ax.set_title(f"Distinctive words — {EN[k]} label")
        ax.set_xlabel("relative frequency ratio vs. other labels")
        for y_, v in enumerate([v for _, v in top]):
            ax.text(v, y_, f" {v:.2f}", va="center", fontsize=8)
        ax.set_xlim(0, max(v for _, v in top) * 1.15)
        simpan(fig, f"kata_khas_{k}.png")


# ------------------------------------------------------------------ extra
def bagian_extra(d, tr=None, te=None, pred=None):
    print("[EXTRA]")
    from sklearn.pipeline import Pipeline
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.svm import SVC
    from sklearn.model_selection import learning_curve, StratifiedKFold

    if tr is None:
        tr, te = muat_latih_uji_model()

    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_df=0.95,
                           sublinear_tf=True, max_features=20000)
    Xv = vec.fit_transform(tr["x"])
    lr = LogisticRegression(C=10, max_iter=3000, class_weight="balanced").fit(Xv, tr["y"])
    nama = np.array(vec.get_feature_names_out())
    for i, k in enumerate(lr.classes_):
        idx = np.argsort(lr.coef_[i])[-12:]
        fig, ax = plt.subplots(figsize=(8, 4.8))
        ax.barh(nama[idx], lr.coef_[i][idx], color=WARNA.get(k, "#3b6ea5"))
        ax.set_title(f"Top features driving '{EN.get(k, k)}' (Logistic Regression coefficients)")
        ax.set_xlabel("coefficient")
        for y_, v in enumerate(lr.coef_[i][idx]):
            ax.text(v, y_, f" {v:.3f}", va="center", fontsize=8)
        ax.set_xlim(lr.coef_[i][idx].min() * 1.1 if lr.coef_[i][idx].min() < 0 else 0,
                    lr.coef_[i][idx].max() * 1.15)
        simpan(fig, f"extra_fitur_teratas_{k}.png")

    for nm, clf in [
        ("SVM linear", SVC(kernel="linear", C=10, class_weight="balanced")),
        ("Logistic Regression", LogisticRegression(C=10, max_iter=2000, class_weight="balanced")),
    ]:
        pipe = Pipeline([
            ("t", TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_df=0.95,
                                   sublinear_tf=True, max_features=20000)),
            ("c", clf),
        ])
        sz, a_tr, a_va = learning_curve(
            pipe, tr["x"], tr["y"],
            cv=StratifiedKFold(3, shuffle=True, random_state=42),
            train_sizes=[0.2, 0.4, 0.6, 0.8, 1.0],
            scoring="f1_macro", n_jobs=1)
        fig, ax = plt.subplots(figsize=(7.5, 4.8))
        ax.plot(sz, a_tr.mean(1), marker="o", label="Training", color="#3b6ea5")
        ax.fill_between(sz, a_tr.mean(1) - a_tr.std(1), a_tr.mean(1) + a_tr.std(1),
                        alpha=.15, color="#3b6ea5")
        ax.plot(sz, a_va.mean(1), marker="o", label="Validation (CV)", color="#e08e0b")
        ax.fill_between(sz, a_va.mean(1) - a_va.std(1), a_va.mean(1) + a_va.std(1),
                        alpha=.15, color="#e08e0b")
        ax.set_title(f"Learning curve — {nm}")
        ax.set_xlabel("number of training samples")
        ax.set_ylabel("F1-macro")
        ax.legend()
        simpan(fig, f"extra_learning_curve_{nm.lower().replace(' ', '_')}.png")

    if pred is not None:
        p = pred.copy()
        p["salah"] = p["SVM"] != p["y"]
        p["n_kata"] = p["text"].astype(str).str.findall(r"[A-Za-z]+").str.len()
        rs = (p.groupby("rs_name").agg(n=("salah", "size"),
                                        salah=("salah", "mean"))
                .query("n >= 20").sort_values("salah"))
        fig, ax = plt.subplots(figsize=(9, 4.8))
        ax.barh(rs.index, rs["salah"] * 100, color="#c0504d")
        ax.set_title("SVM error rate per hospital (n >= 20)")
        ax.set_xlabel("% errors")
        for y_, (nm_, n_, s_) in enumerate(zip(rs.index, rs["n"], rs["salah"])):
            ax.text(s_ * 100, y_, f" {s_ * 100:.1f}% (n={n_})", va="center", fontsize=8)
        ax.set_xlim(0, max(rs["salah"].max() * 100 * 1.35, 1))
        for tick in ax.get_yticklabels(): tick.set_fontsize(9)
        simpan(fig, "extra_kesalahan_per_rs.png")

        p["rentang"] = pd.cut(p["n_kata"], [-1, 3, 8, 20, 1000],
                              labels=["<=3", "4-8", "9-20", ">20"])
        g = p.groupby("rentang").agg(n=("salah", "size"), salah=("salah", "mean"))
        fig, ax = plt.subplots(figsize=(7.5, 4.6))
        ax.bar(g.index.astype(str), g["salah"] * 100, color="#5b8db8")
        ax.set_title("SVM error rate by review length (words)")
        ax.set_xlabel("word count range"); ax.set_ylabel("% errors")
        ax.set_ylim(0, max(g["salah"].max() * 100 * 1.25, 1))
        for i, (n, s) in enumerate(zip(g["n"], g["salah"])):
            ax.text(i, s * 100, f"n={n}", ha="center", va="bottom", fontsize=8)
        simpan(fig, "extra_kesalahan_per_panjang.png")

        sal = p[p["salah"]][["rs_name", "rating", "text", "y", "SVM"]]\
            .rename(columns={"y": "true_label", "SVM": "SVM_prediction"})
        sal.to_csv(os.path.join(OUT, "extra_daftar_kesalahan_SVM.csv"),
                   index=False, encoding="utf-8-sig")
        print(f"  -> list of {len(sal)} SVM errors saved")


# ------------------------------------------------------------------ main
if __name__ == "__main__":
    d = baca_data()
    tr = te = pred = None
    if "tabel" in BAGIAN: bagian_tabel()
    if "cm" in BAGIAN: tr, te, pred = bagian_cm()
    if "eda" in BAGIAN: bagian_eda(d)
    if "wordcloud" in BAGIAN: bagian_wordcloud(d)
    if "extra" in BAGIAN: bagian_extra(d, tr, te, pred)
    print(f"\nDone. All outputs are in the '{OUT}/' folder.")