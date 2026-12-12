from sklearn.feature_extraction.text import TfidfVectorizer

# Contoh 3 dokumen (Ulasan 1, Ulasan 2, Ulasan 3)
dokumen = [
    "pelayanan lambat",      # Ulasan 1
    "pelayanan ramah",       # Ulasan 2
    "dokter pelayanan cepat" # Ulasan 3 (sebagai pembanding)
]

# Menggunakan parameter persis seperti di kode skripsi kamu
vectorizer = TfidfVectorizer(ngram_range=(1,2), min_df=1, max_df=0.95, sublinear_tf=True)
X = vectorizer.fit_transform(dokumen)

# Cetak hasilnya
import pandas as pd
df = pd.DataFrame(X.toarray(), columns=vectorizer.get_feature_names_out())
print(df[['pelayanan', 'lambat', 'ramah', 'dokter']].head(2))