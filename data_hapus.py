import os
import pandas as pd

# Daftar file yang mau dicek
FILES = [
    ("train2_fixed.csv",                      "train awal (sebelum v3)"),
    ("Data Uji Sep-Okt 2026.csv",               "test awal (sebelum v3)"),
    ("train_label_final_v3.csv",             "train final (v3)"),
    ("test_ground_truth_konsensus_v3.csv",   "test final (v3)"),
]

print("=" * 72)
print(f"{'File':<42} {'Baris':>8}  Keterangan")
print("=" * 72)

results = {}
for fn, desc in FILES:
    if not os.path.exists(fn):
        print(f"{fn:<42} {'(tidak ada)':>12}  {desc}")
        continue
    n = len(pd.read_csv(fn))
    results[fn] = n
    print(f"{fn:<42} {n:>8}  {desc}")

print("=" * 72)

# Rekap
if "train2_fixed.csv" in results and "Data Uji Sep-Okt 2026.csv" in results:
    train_awal = results["train2_fixed.csv"]
    test_awal  = results["Data Uji Sep-Okt 2026.csv"]
    total_awal = train_awal + test_awal
    print(f"\nTOTAL AWAL (sebelum v3):")
    print(f"  Train : {train_awal:>6}")
    print(f"  Test  : {test_awal:>6}")
    print(f"  Total : {total_awal:>6}")

if "train_label_final_v3.csv" in results and "test_ground_truth_konsensus_v3.csv" in results:
    train_v3 = results["train_label_final_v3.csv"]
    test_v3  = results["test_ground_truth_konsensus_v3.csv"]
    total_v3 = train_v3 + test_v3
    print(f"\nTOTAL V3 (dipakai model):")
    print(f"  Train : {train_v3:>6}")
    print(f"  Test  : {test_v3:>6}")
    print(f"  Total : {total_v3:>6}")

if "train2_fixed.csv" in results and "train_label_final_v3.csv" in results:
    print(f"\nSELISIH:")
    print(f"  Train: {results['train2_fixed.csv'] - results['train_label_final_v3.csv']} dihapus")
    print(f"  Test : {results['Data Uji Sep-Okt 2026.csv'] - results['test_ground_truth_konsensus_v3.csv']} dihapus")