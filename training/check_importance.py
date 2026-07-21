import joblib
import pandas as pd
from pathlib import Path

TRAIN_DIR = Path(r"C:\Python\backend_skripsi_alpa\training\output")
PREPROC_DIR = Path(r"C:\Python\backend_skripsi_alpa\preprocessing\output")

# Load model
model = joblib.load(TRAIN_DIR / "rf_model.joblib")

# Fitur yang digunakan
features = ['Umur (bulan)', 'Jenis Kelamin', 'Berat Badan', 'Tinggi Badan (cm)', 'LiLA']

# Ambil nilai feature importance
importances = model.feature_importances_

print("=== TINGKAT PENGARUH VARIABEL (FEATURE IMPORTANCE) ===")
for feature, imp in zip(features, importances):
    print(f"{feature}: {imp * 100:.2f}%")
