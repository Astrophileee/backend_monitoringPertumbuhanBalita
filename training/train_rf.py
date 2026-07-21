import argparse
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import joblib
from pathlib import Path

# Setup Default Paths
BASE_DIR = Path(__file__).resolve().parent
DEFAULT_PREPROC_DIR = BASE_DIR.parent / "preprocessing" / "output"
DEFAULT_OUTPUT_DIR = BASE_DIR / "output"

def parse_args():
    parser = argparse.ArgumentParser(description="Training model Random Forest untuk Status Gizi Balita")
    
    parser.add_argument(
        "--train-x-path",
        type=Path,
        default=DEFAULT_PREPROC_DIR / "X_train.csv",
        help="Path ke file X_train CSV"
    )
    parser.add_argument(
        "--train-y-path",
        type=Path,
        default=DEFAULT_PREPROC_DIR / "y_train.csv",
        help="Path ke file y_train CSV"
    )
    parser.add_argument(
        "--test-x-path",
        type=Path,
        default=DEFAULT_PREPROC_DIR / "X_test.csv",
        help="Path ke file X_test CSV"
    )
    parser.add_argument(
        "--test-y-path",
        type=Path,
        default=DEFAULT_PREPROC_DIR / "y_test.csv",
        help="Path ke file y_test CSV"
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Direktori output untuk menyimpan model"
    )
    parser.add_argument(
        "--n-estimators",
        type=int,
        default=100,
        help="Jumlah trees dalam Random Forest"
    )
    parser.add_argument(
        "--random-state",
        type=int,
        default=42,
        help="Random state"
    )
    
    return parser.parse_args()

def main():
    args = parse_args()
    
    print("Mulai proses training model Random Forest...")
    
    # 1. Load Data
    print(f"Loading data latih dari: {args.train_x_path} dan {args.train_y_path}")
    X_train = pd.read_csv(args.train_x_path)
    y_train = pd.read_csv(args.train_y_path).squeeze() # Squeeze to series
    
    print(f"Loading data uji dari: {args.test_x_path} dan {args.test_y_path}")
    X_test = pd.read_csv(args.test_x_path)
    y_test = pd.read_csv(args.test_y_path).squeeze()
    
    # 2. Inisialisasi Model
    print(f"Inisialisasi Random Forest dengan n_estimators={args.n_estimators}")
    model = RandomForestClassifier(
        n_estimators=args.n_estimators,
        random_state=args.random_state,
        n_jobs=-1 # Gunakan semua core CPU
    )
    
    # 3. Training
    print("Melatih model (ini mungkin butuh beberapa waktu)...")
    model.fit(X_train, y_train)
    
    # 4. Evaluasi
    print("Evaluasi model pada data uji...")
    y_pred = model.predict(X_test)
    
    acc = accuracy_score(y_test, y_pred)
    print(f"\nAkurasi Model: {acc * 100:.2f}%")
    
    print("\nLaporan Klasifikasi:")
    print(classification_report(y_test, y_pred))
    
    print("Confusion Matrix:")
    print(confusion_matrix(y_test, y_pred))
    
    # 5. Simpan Model
    args.output_dir.mkdir(parents=True, exist_ok=True)
    model_path = args.output_dir / "rf_model.joblib"
    
    print(f"\nMenyimpan model ke {model_path}...")
    joblib.dump(model, model_path)
    
    print("Proses training selesai!")

if __name__ == "__main__":
    main()
