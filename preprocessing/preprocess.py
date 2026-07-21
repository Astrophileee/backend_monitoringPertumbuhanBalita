import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
import joblib
from pathlib import Path

# Setup Path
BASE_DIR = Path(__file__).resolve().parent
DATASET_PATH = BASE_DIR / "dataset_final_skripsi.csv"
OUTPUT_DIR = BASE_DIR / "output"

# Create output directory if it doesn't exist
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

def main():
    print("Mulai proses preprocessing...")
    
    # 1. Load Dataset
    print(f"Membaca dataset dari: {DATASET_PATH}")
    df = pd.read_csv(DATASET_PATH)
    
    # 2. Data Cleansing
    print("Menghapus baris dengan nilai kosong (NA)...")
    df = df.dropna()
    
    # Menghapus duplikat jika diperlukan (opsional, tapi disarankan)
    df = df.drop_duplicates()
    
    # 3. Pisahkan Fitur (X) dan Target (y)
    # Fitur: Umur (bulan), Jenis Kelamin, Tinggi Badan (cm)
    # Target: Status Gizi
    X = df[['Umur (bulan)', 'Jenis Kelamin', 'Tinggi Badan (cm)']].copy()
    y = df['Status Gizi'].copy()
    
    # 4. Encoding
    print("Melakukan proses encoding...")
    # Encoding Variabel Target
    target_encoder = LabelEncoder()
    y_encoded = target_encoder.fit_transform(y)
    
    # Simpan nama kelas untuk mapping nanti di API
    print(f"Kelas target ditemukan: {target_encoder.classes_}")
    
    # Encoding Variabel Kategorik (Jenis Kelamin)
    jk_encoder = LabelEncoder()
    X['Jenis Kelamin'] = jk_encoder.fit_transform(X['Jenis Kelamin'])
    
    # 5. Feature Scaling (Standardization)
    print("Melakukan feature scaling...")
    scaler = StandardScaler()
    # Fitur numerik yang perlu diskalakan
    numeric_cols = ['Umur (bulan)', 'Tinggi Badan (cm)']
    X[numeric_cols] = scaler.fit_transform(X[numeric_cols])
    
    # 6. Train-Test Split (80:20)
    print("Membagi data latih dan data uji (80:20)...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y_encoded, test_size=0.20, random_state=42, stratify=y_encoded
    )
    
    # 7. Simpan Output CSV
    print("Menyimpan hasil proses ke direktori output...")
    X_train.to_csv(OUTPUT_DIR / "X_train.csv", index=False)
    X_test.to_csv(OUTPUT_DIR / "X_test.csv", index=False)
    
    # Simpan Y dalam bentuk DataFrame
    pd.DataFrame(y_train, columns=['Status Gizi']).to_csv(OUTPUT_DIR / "y_train.csv", index=False)
    pd.DataFrame(y_test, columns=['Status Gizi']).to_csv(OUTPUT_DIR / "y_test.csv", index=False)
    
    # 8. Simpan Object Encoder dan Scaler
    print("Menyimpan object encoder dan scaler menggunakan joblib...")
    joblib.dump(target_encoder, OUTPUT_DIR / "target_encoder.joblib")
    joblib.dump(jk_encoder, OUTPUT_DIR / "jk_encoder.joblib")
    joblib.dump(scaler, OUTPUT_DIR / "scaler.joblib")
    
    print("Preprocessing selesai dengan sukses!")

if __name__ == "__main__":
    main()
