import pandas as pd

# 1. Load data
train = pd.read_csv("train_fixed.csv")
test = pd.read_csv("test2_fixed.csv")
print(f"Test awal: {len(test)}")

# 2. Cari duplikat
train_texts = set(train['teks'].astype(str).str.lower().str.strip())
mask_dup = test['text'].astype(str).str.lower().str.strip().isin(train_texts)

# 3. Buang duplikat
test_clean = test[~mask_dup].copy()

# 4. Simpan file baru
test_clean.to_csv("test2_final_no_dup.csv", index=False)

# 5. Tampilkan distribusi kelas baru untuk paper
print("\n=== STATISTIK BARU UNTUK PAPER ===")
print(f"Test data baru: {len(test_clean)}")
print("Distribusi label:")
print(test_clean['label'].value_counts())