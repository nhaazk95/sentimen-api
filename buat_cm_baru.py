import pandas as pd
import joblib
import numpy as np
import re
import unicodedata
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix

# 1. Fungsi Preprocessing (sama persis dengan kodemu)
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

# 2. Load Data dan Model
print("Memuat data dan model...")
test = pd.read_csv("test2_final_no_dup.csv")
model = joblib.load("model_terbaik1.pkl") # Pastikan nama file model ini sesuai dengan yang kamu simpan

# 3. Prediksi
print("Melakukan prediksi...")
test['clean'] = test['text'].apply(bersihkan)
test['y_actual'] = test['label'].astype(str).str.lower().str.strip()
test['y_pred'] = model.predict(test['clean'])

# 4. Hitung Confusion Matrix
labels = ['negatif', 'netral', 'positif']
labels_en = ['Negative', 'Neutral', 'Positive']
cm = confusion_matrix(test['y_actual'], test['y_pred'], labels=labels)

print("\n=== CONFUSION MATRIX BARU ===")
print(pd.DataFrame(cm, index=labels_en, columns=labels_en))

# 5. Gambar Confusion Matrix (Gaya sama seperti di paper)
pct = cm / cm.sum(axis=1, keepdims=True)
ann = np.array([[f"{cm[i, j]}\n({pct[i, j] * 100:.1f}%)" for j in range(3)] for i in range(3)])

fig, ax = plt.subplots(figsize=(6, 5))
sns.heatmap(pct, annot=ann, fmt="", cmap="Blues", vmin=0, vmax=1, cbar=True, ax=ax,
            xticklabels=labels_en, yticklabels=labels_en, linewidths=.5, annot_kws={"fontsize": 12})
ax.set_title("Confusion Matrix SVM", fontweight="bold", pad=15)
ax.set_xlabel("Predicted")
ax.set_ylabel("Actual")

plt.tight_layout()
plt.savefig("confusion_matrix_svm.png", dpi=300, bbox_inches='tight')
print("\n-> Gambar berhasil disimpan sebagai 'confusion_matrix_svm.png'")