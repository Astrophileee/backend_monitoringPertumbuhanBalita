import pandas as pd
from pathlib import Path

DATASET_PATH = Path(r"C:\Python\backend_skripsi_alpa\preprocessing\dataset_final_skripsi.csv")
df = pd.read_csv(DATASET_PATH)

subset = df[(df['Umur (bulan)'] == 6) & (df['Tinggi Badan (cm)'] >= 69) & (df['Tinggi Badan (cm)'] <= 71) & (df['Berat Badan'] >= 6.5) & (df['Berat Badan'] <= 7.5)]
print(f"Sample data for Umur=6, TB=69-71, BB=6.5-7.5:")
print(subset.head(10)[['Umur (bulan)', 'Jenis Kelamin', 'Berat Badan', 'Tinggi Badan (cm)', 'LiLA', 'Status Gizi']])

subset_lila = df[(df['Umur (bulan)'] == 6) & (df['LiLA'] <= 11.6)]
print(f"\nSample data for Umur=6, LILA <= 11.6:")
print(subset_lila.head(10)[['Umur (bulan)', 'Jenis Kelamin', 'Berat Badan', 'Tinggi Badan (cm)', 'LiLA', 'Status Gizi']])
