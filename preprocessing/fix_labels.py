import pandas as pd
from pathlib import Path

# Path ke dataset
DATASET_PATH = Path(r"C:\Python\backend_skripsi_alpa\preprocessing\dataset_final_skripsi.csv")

# Baca dataset
print("Membaca dataset...")
df = pd.read_csv(DATASET_PATH)

# Lakukan pemetaan ulang label
label_map = {
    'severely stunted': 'gizi buruk',
    'stunted': 'gizi kurang',
    'normal': 'normal',
    'tinggi': 'gizi lebih'
}

print("Mengubah label Status Gizi...")
df['Status Gizi'] = df['Status Gizi'].replace(label_map)

# Tampilkan beberapa sampel untuk konfirmasi
print(df['Status Gizi'].value_counts())

# Simpan kembali (timpa)
print("Menyimpan dataset...")
df.to_csv(DATASET_PATH, index=False)
print("Selesai!")
