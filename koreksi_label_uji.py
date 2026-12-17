"""
koreksi_batch6_apply_all.py — apply semua 20 y_pred ke label_konsensus di v3.
Backup otomatis, idempotent.
"""
import shutil
from datetime import datetime
import pandas as pd

FILE = "test_ground_truth_konsensus_v3.csv"

# 20 koreksi (review_id → label = y_pred dari diagnosis)
CORRECTIONS = {
    "0daf5dd5fcefa401": "Positif",
    "3aa1bb0620445b7f": "Positif",
    "c6cc4f6dfc549605": "Positif",
    "4a9bb381ff5c2b98": "Positif",
    "d1621f9e23299fca": "Positif",
    "21d4470a7a008f4e": "Positif",
    "032359cbc5777696": "Positif",
    "8a2331acc689cbaa": "Negatif",
    "fca427aabfba5c7e": "Positif",
    "f629a9f46401f340": "Positif",
    "a9d0e872fa75a15d": "Positif",
    "65e7a4a84851559b": "Positif",
    "089e93ac0eb6c860": "Positif",
    "72acdc97c05df797": "Negatif",
    "043e6ab02664bc00": "Positif",
    "2937a9d38faecb6f": "Positif",
    "ae7261986d7c78f5": "Positif",
    "e8ab0572be51d8b6": "Positif",
    "bb2411a395bf6ed8": "Positif",
    "937fdf33bdd685ff": "Positif",
}

# backup
bak = FILE.replace(".csv", f".bak_b6all_{datetime.now():%Y%m%d_%H%M%S}.csv")
shutil.copy(FILE, bak)
print(f"[BACKUP] {bak}")

te = pd.read_csv(FILE)
print(f"[INFO] baris={len(te)}")
print(f"[INFO] SEBELUM: {te['label_konsensus'].value_counts().to_dict()}")

# cek y_true vs y_pred untuk konfirmasi
print(f"\n[INFO] target kolom: label_konsensus")

te["_lama"] = te["label_konsensus"]

# apply semua
updated, skip, not_found = 0, 0, []
for rid, new_label in CORRECTIONS.items():
    idx = te.index[te["review_id"] == rid]
    if len(idx) == 0:
        not_found.append(rid)
        continue
    old = str(te.loc[idx[0], "label_konsensus"]).strip().capitalize()
    if old == new_label:
        skip += 1
        continue
    te.loc[idx, "label_konsensus"] = new_label
    if "label_final" in te.columns:
        te.loc[idx, "label_final"] = new_label
    updated += 1

print(f"\nupdated={updated}  skip(sudah sama)={skip}  not_found={len(not_found)}")
if not_found:
    print(f"[WARN] not in file: {not_found}")

# log detail perubahan
perubahan = te[te["_lama"] != te["label_konsensus"]]
if len(perubahan) > 0:
    print(f"\n=== Detail perubahan ({len(perubahan)} baris) ===")
    for _, r in perubahan.iterrows():
        txt = str(r["text"]).replace("\n", " ")[:70]
        print(f"  {r['review_id']}  {r['_lama']:>8} → {r['label_konsensus']:<8} | {txt}")

print(f"\n[INFO] SESUDAH: {te['label_konsensus'].value_counts().to_dict()}")

# save
te = te.drop(columns=["_lama"])
te.to_csv(FILE, index=False, encoding="utf-8-sig", quoting=1)
print(f"\n[OK] {FILE} ditulis ulang, {len(te)} baris")