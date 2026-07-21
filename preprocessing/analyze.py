import pandas as pd
from pathlib import Path

DATASET_PATH = Path(r"C:\Python\backend_skripsi_alpa\preprocessing\dataset_final_skripsi.csv")
df = pd.read_csv(DATASET_PATH)

# Look for cases around 6 months, TB around 70
subset = df[(df['Umur (bulan)'] == 6) & (df['Tinggi Badan (cm)'] >= 69) & (df['Tinggi Badan (cm)'] <= 71)]
print(f"Sample data for Umur=6, TB=69-71:")
print(subset.head(10)[['Umur (bulan)', 'Jenis Kelamin', 'Berat Badan', 'Tinggi Badan (cm)', 'Status Gizi']])

# Let's also check cases where Status Gizi == 'stunted' for Umur = 6
subset_stunted = df[(df['Umur (bulan)'] == 6) & (df['Status Gizi'] == 'stunted')]
print(f"\nSample 'stunted' data for Umur=6:")
print(subset_stunted.head(10)[['Umur (bulan)', 'Jenis Kelamin', 'Berat Badan', 'Tinggi Badan (cm)', 'Status Gizi']])
