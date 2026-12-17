import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, recall_score, precision_score, confusion_matrix

# load konsensus
df = pd.read_csv("test_ground_truth_konsensus.csv")

# load prediksi SVM (pastikan kolom review_id dan pred_svm ada)
pred = pd.read_csv("prediksi_svm_2284.csv")  # sesuaikan nama file
eval_df = df.merge(pred[["review_id", "pred_svm"]], on="review_id", how="inner")

# normalisasi huruf kecil
eval_df["y_true"] = eval_df["label_konsensus"].astype(str).str.lower().str.strip()
eval_df["y_pred"] = eval_df["pred_svm"].astype(str).str.lower().str.strip()

y_true, y_pred = eval_df["y_true"], eval_df["y_pred"]

print("N evaluasi      :", len(eval_df))
print("Accuracy        :", round(accuracy_score(y_true, y_pred), 4))
print("F1-macro        :", round(f1_score(y_true, y_pred, average="macro", zero_division=0), 4))
print("Precision macro :", round(precision_score(y_true, y_pred, average="macro", zero_division=0), 4))
print("Recall macro    :", round(recall_score(y_true, y_pred, average="macro", zero_division=0), 4))
print("Confusion matrix:\n", confusion_matrix(y_true, y_pred, labels=["negatif","netral","positif"]))