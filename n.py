import pandas as pd

# Load data latih dan uji
train = pd.read_csv("train_fixed.csv")
test = pd.read_csv("test2_fixed.csv")

# Satukan kolom yang diperlukan (samakan nama RS dan label)
train_clean = pd.DataFrame({'rs': train['rs'], 'label': train['label_final'].astype(str).str.lower()})
test_clean = pd.DataFrame({'rs': test['rs_name'], 'label': test['label'].astype(str).str.lower()})
df = pd.concat([train_clean, test_clean], ignore_index=True)

# Filter 3 RS yang diminta reviewer
rs_target = ['Jatiwinangun', 'Budhi Asih', 'Santa Elisabeth']

for rs in rs_target:
    # Cari nama RS yang mengandung kata kunci tersebut
    sub = df[df['rs'].str.contains(rs, case=False, na=False)]
    total = len(sub)
    neg = len(sub[sub['label'] == 'negatif'])
    persen = (neg / total * 100) if total > 0 else 0
    print(f"RS {rs}: Total={total}, Negatif={neg} ({persen:.1f}%)")