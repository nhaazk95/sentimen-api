import pandas as pd
import os

def cek_rating_5_negatif(file_path):
    if not os.path.exists(file_path):
        print(f"File {file_path} tidak ditemukan.")
        return

    print(f"\n=== MENGECEK FILE: {file_path} ===")
    df = pd.read_csv(file_path)
    
    # Deteksi nama kolom (karena beda file beda nama kolom)
    col_text = 'text' if 'text' in df.columns else 'teks'
    col_label = 'label' if 'label' in df.columns else 'label_final'
    col_rs = 'rs_name' if 'rs_name' in df.columns else 'rs'
    
    # Pastikan rating berupa angka
    df['rating'] = pd.to_numeric(df['rating'], errors='coerce')
    
    # Pastikan label huruf kecil semua untuk pencarian
    df[col_label] = df[col_label].astype(str).str.lower().str.strip()
    
    # FILTER: Rating == 5 DAN Label == 'negatif'
    hasil = df[(df['rating'] == 5) & (df[col_label] == 'negatif')]
    
    print(f"Jumlah ulasan Rating 5 tapi Negatif: {len(hasil)}")
    
    if len(hasil) > 0:
        # Tampilkan 10 data pertama di layar
        print("\n--- 10 Sampel Pertama ---")
        print(hasil[[col_rs, 'rating', col_text]].head(10).to_string(index=False))
        
        # Simpan semua hasilnya ke file CSV baru
        out_name = f"temuan_rating5_negatif_{file_path}"
        hasil.to_csv(out_name, index=False)
        print(f"\n[INFO] Data lengkap disimpan ke: {out_name}")
    else:
        print("Tidak ada ulasan rating 5 yang berlabel negatif (data bersih).")

# Jalankan untuk kedua file
cek_rating_5_negatif('test2_final_no_dup.csv')
cek_rating_5_negatif('train_fixed.csv')