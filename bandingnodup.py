import pandas as pd
import numpy as np
import re
import unicodedata
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.naive_bayes import MultinomialNB, ComplementNB
from sklearn.metrics import classification_report, f1_score, accuracy_score, recall_score

# 1. Siapkan fungsi preprocessing (sama persis dengan kodemu)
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

# 2. Load data latih dan data uji (yang sudah dibuang duplikatnya)
print("Memuat data...")
train = pd.read_csv("train_fixed.csv")
test = pd.read_csv("test2_final_no_dup.csv") # <--- File uji baru

train['x'] = train['teks'].apply(bersihkan)
train['y'] = train['label_final'].astype(str).str.lower().str.strip()
train = train[train['y'].isin(['negatif', 'netral', 'positif'])]
train = train[train['x'] != ""]

test['x'] = test['text'].apply(bersihkan)
test['y'] = test['label'].astype(str).str.lower().str.strip()

X_train, y_train = train['x'], train['y']
X_test, y_test = test['x'], test['y']

# 3. Definisikan fitur TF-IDF (sama seperti kodemu)
word_tfidf = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_df=0.95, sublinear_tf=True, max_features=30000)
char_tfidf = TfidfVectorizer(analyzer='char_wb', ngram_range=(3, 5), min_df=3, sublinear_tf=True, max_features=30000)
tfidf_union = FeatureUnion([('word', word_tfidf), ('char', char_tfidf)])

cw = {'negatif': 3.0, 'netral': 3.0, 'positif': 1.0}

models = {
    "Logistic Regression": LogisticRegression(C=10, max_iter=2000, class_weight=cw, random_state=42),
    "Random Forest": RandomForestClassifier(n_estimators=200, max_depth=50, class_weight=cw, random_state=42, n_jobs=-1),
    "Naive Bayes": MultinomialNB(alpha=0.1),
    "Complement NB": ComplementNB(alpha=0.5)
}

# 4. Latih dan Uji Model
print("\n=== HASIL EVALUASI MODEL LAIN (TANPA DUPLIKAT) ===\n")
for name, clf in models.items():
    print(f"Melatih {name}...")
    pipe = Pipeline([("tfidf", tfidf_union), ("clf", clf)])
    pipe.fit(X_train, y_train)
    y_pred = pipe.predict(X_test)
    
    # Cetak Metrik
    f1_mac = f1_score(y_test, y_pred, average='macro')
    acc = accuracy_score(y_test, y_pred)
    recalls = recall_score(y_test, y_pred, labels=['negatif', 'netral', 'positif'], average=None, zero_division=0)
    
    print(f"Macro-F1 : {f1_mac:.4f}")
    print(f"Accuracy : {acc:.4f}")
    print(f"Recall Neg: {recalls[0]:.4f} | Recall Net: {recalls[1]:.4f} | Recall Pos: {recalls[2]:.4f}")
    print("-" * 50)