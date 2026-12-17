import os, glob
from datetime import datetime
import pandas as pd

FILE = "test_ground_truth_konsensus.csv"
print(f"[1] path     : {os.path.abspath(FILE)}")
print(f"[1] mtime    : {datetime.fromtimestamp(os.path.getmtime(FILE))}")
print(f"[1] size     : {os.path.getsize(FILE):,} bytes")

te = pd.read_csv(FILE)
print(f"\n[2] rows={len(te)}, cols={len(te.columns)}")
print(f"[2] kolom    : {te.columns.tolist()[:8]} ...")

print(f"\n[3] Distribusi label_konsensus SEKARANG:")
print(te["label_konsensus"].value_counts().to_string())

if "label" in te.columns:
    print(f"\n[3b] Distribusi label (alias) SEKARANG:")
    print(te["label"].value_counts().to_string())

print(f"\n[4] Cek 5 review_id yang dikoreksi:")
checks = {
    "692fdfe0c6eec0aa": "Netral",
    "20cf4466e2ccb2ea": "Positif",
    "08ea477d81538b06": "Positif",
    "21d4470a7a008f4e": "Negatif",
    "8a2331acc689cbaa": "Negatif",
}
for rid, expected in checks.items():
    sub = te[te["review_id"] == rid]
    if len(sub) == 0:
        print(f"    {rid}  NOT FOUND  (harusnya {expected})")
    else:
        got = str(sub["label_konsensus"].values[0]).strip()
        status = "✓ OK" if got.capitalize() == expected else f"✗ MISMATCH (got={got})"
        print(f"    {rid}  {status}")

print(f"\n[5] Null di label_konsensus: {te['label_konsensus'].isna().sum()}")
print(f"[5] Unique values label_konsensus:")
print(te["label_konsensus"].dropna().unique().tolist())

print(f"\n[6] Backup file terbaru:")
baks = sorted(glob.glob("test_ground_truth_konsensus.bak_*.csv"))
if baks:
    latest = baks[-1]
    print(f"    {latest}  ({os.path.getsize(latest):,} bytes)")
    tb = pd.read_csv(latest)
    print(f"    backup rows: {len(tb)}")
    print(f"    backup dist: {tb['label_konsensus'].value_counts().to_dict()}")
else:
    print("    (tidak ada backup)")

print(f"\n[7] Apakah fullujimodel.py masih pakai nama file ini?")
with open("fullujimodel.py", "r", encoding="utf-8") as f:
    code = f.read()
for line in code.splitlines():
    if "TEST_FILE" in line and "=" in line:
        print(f"    {line.strip()}")
    if "TRAIN_FILE" in line and "=" in line:
        print(f"    {line.strip()}")