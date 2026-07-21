from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
import joblib
import pandas as pd
from pathlib import Path

# Setup Paths
BASE_DIR = Path(__file__).resolve().parent
PREPROC_DIR = BASE_DIR.parent / "preprocessing" / "output"
TRAIN_DIR = BASE_DIR.parent / "training" / "output"

app = FastAPI(
    title="API Monitoring Balita",
    description="API untuk memprediksi status gizi balita menggunakan Random Forest",
    version="1.0.0"
)

# Global variables untuk model dan encoder
model = None
scaler = None
jk_encoder = None
target_encoder = None

@app.on_event("startup")
def load_models():
    global model, scaler, jk_encoder, target_encoder
    
    try:
        print("Memuat model dan objek preprocessing...")
        model = joblib.load(TRAIN_DIR / "rf_model.joblib")
        scaler = joblib.load(PREPROC_DIR / "scaler.joblib")
        jk_encoder = joblib.load(PREPROC_DIR / "jk_encoder.joblib")
        target_encoder = joblib.load(PREPROC_DIR / "target_encoder.joblib")
        print("Semua objek berhasil dimuat!")
    except Exception as e:
        print(f"Gagal memuat model/objek preprocessing: {e}")
        # Jangan raise exception di sini agar aplikasi tidak crash saat diimport, 
        # tapi endpoint akan gagal jika diakses

class DataBalita(BaseModel):
    umur_bulan: int = Field(..., description="Umur balita dalam bulan")
    jenis_kelamin: str = Field(..., description="Jenis kelamin ('laki-laki' atau 'perempuan')")
    berat_badan: float = Field(..., description="Berat badan balita (kg)")
    tinggi_badan: float = Field(..., description="Tinggi badan balita (cm)")
    lila: float = Field(..., description="Lingkar Lengan Atas (cm)")

class PrediksiResponse(BaseModel):
    status_gizi: str

@app.get("/")
def read_root():
    return {"message": "API Monitoring Balita (Random Forest) is running!"}

@app.post("/predict", response_model=PrediksiResponse)
def predict(data: DataBalita):
    if model is None or scaler is None or jk_encoder is None or target_encoder is None:
        raise HTTPException(status_code=500, detail="Model atau objek preprocessing belum dimuat.")

    try:
        # Validasi jenis kelamin sebelum encode (opsional tapi aman)
        jk_input = data.jenis_kelamin.lower()
        if jk_input not in jk_encoder.classes_:
            raise HTTPException(status_code=400, detail=f"Jenis kelamin tidak valid. Harus salah satu dari {jk_encoder.classes_}")

        # Buat dataframe untuk input
        input_data = pd.DataFrame([{
            'Umur (bulan)': data.umur_bulan,
            'Jenis Kelamin': jk_input,
            'Tinggi Badan (cm)': data.tinggi_badan
        }])

        # Encoding Jenis Kelamin
        input_data['Jenis Kelamin'] = jk_encoder.transform(input_data['Jenis Kelamin'])

        # Feature Scaling
        numeric_cols = ['Umur (bulan)', 'Tinggi Badan (cm)']
        input_data[numeric_cols] = scaler.transform(input_data[numeric_cols])

        # Prediksi
        pred_encoded = model.predict(input_data)[0]

        # Decode hasil prediksi
        pred_label = target_encoder.inverse_transform([pred_encoded])[0]

        return PrediksiResponse(status_gizi=pred_label)

    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))
