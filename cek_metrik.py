import pandas as pd
import joblib
from model_baru import bersihkan # Pastikan fungsi preprocess kamu bisa diimport

# 1. Load data uji yang sudah dibersihkan dari duplikat
test = pd.read_csv("test2_final_no_dup.csv")

# 2. Load model yang sudah jadi (tidak perlu training lagi)
# Ganti 'model_terbaik1.pkl' dengan nama file model yang kamu simpan di script bandingkan_model.py
model = joblib.load("model_terbaik1.pkl") 

# 3. Prediksi
test['x'] = test['text'].apply(bersihkan)
test['y'] = test['label'].astype(str).str.lower().str.strip()
y_pred = model.predict(test['x'])
test['prediksi'] = y_pred

# 4. Hitung metrik baru
from sklearn.metrics import f1_score, accuracy_score, recall_score, classification_report

print("=== HASIL UJI DATA BARU (TANPA DUPLIKAT) ===")
print(classification_report(test['y'], test['prediksi'], digits=4))
print(f"Macro-F1: {f1_score(test['y'], test['prediksi'], average='macro'):.4f}")
print(f"Accuracy: {accuracy_score(test['y'], test['prediksi']):.4f}")

# Ambil recall per kelas
recalls = recall_score(test['y'], test['prediksi'], average=None, labels=['negatif', 'netral', 'positif'])
print(f"Recall Negatif: {recalls[0]:.4f}")
print(f"Recall Netral : {recalls[1]:.4f}")
print(f"Recall Positif: {recalls[2]:.4f}")