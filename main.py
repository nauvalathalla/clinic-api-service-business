from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import pickle
import pandas as pd
import numpy as np
import os

# Inisialisasi App
app = FastAPI(
    title="Clinic Sales Forecasting API",
    description="API untuk memprediksi omzet dan jumlah pasien menggunakan Holt-Winters Exponential Smoothing",
    version="1.0.0"
)

# Variabel Global untuk menyimpan Model
models = {
    "revenue": None,
    "transaction": None
}

# --- 1. LOAD MODEL SAAT STARTUP ---
@app.on_event("startup")
async def load_models():
    """
    Fungsi ini berjalan otomatis saat server dinyalakan.
    Tujuannya meload file .pkl sekali saja ke memori agar cepat.
    """
    try:
        # Load Model Revenue
        if os.path.exists("model_revenue_forecast.pkl"):
            with open("model_revenue_forecast.pkl", "rb") as f:
                models["revenue"] = pickle.load(f)
            print("✅ Model Revenue berhasil di-load.")
        else:
            print("⚠️ File model_revenue_forecast.pkl tidak ditemukan!")

        # Load Model Transaksi
        if os.path.exists("model_transaction_forecast.pkl"):
            with open("model_transaction_forecast.pkl", "rb") as f:
                models["transaction"] = pickle.load(f)
            print("✅ Model Transaksi berhasil di-load.")
            
    except Exception as e:
        print(f"❌ Gagal meload model: {str(e)}")

# --- 2. DEFINISI OUTPUT JSON (SCHEMA) ---
class ForecastItem(BaseModel):
    tanggal: str
    estimasi_omzet: float
    estimasi_pasien: int

class ForecastResponse(BaseModel):
    status: str
    periode_prediksi: int
    data: list[ForecastItem]

# --- 3. ENDPOINT API ---
@app.get("/", tags=["General"])
def home():
    return {"message": "Clinic AI Service is Running! Go to /docs for documentation."}

@app.get("/predict", response_model=ForecastResponse, tags=["Forecasting"])
def get_forecast(weeks: int = 4):
    """
    Endpoint utama untuk mendapatkan prediksi.
    Parameter:
    - weeks: Berapa minggu ke depan yang ingin diprediksi (Default: 4)
    """
    
    # Validasi Model
    if models["revenue"] is None or models["transaction"] is None:
        raise HTTPException(status_code=500, detail="Model AI belum siap atau file .pkl hilang.")

    try:
        # Lakukan Prediksi (Forecasting)
        pred_rev = models["revenue"].forecast(weeks)
        pred_tx = models["transaction"].forecast(weeks)
        
        # Format Hasil ke JSON yang rapi
        results = []
        for date, rev, tx in zip(pred_rev.index, pred_rev, pred_tx):
            results.append({
                "tanggal": date.strftime('%Y-%m-%d'),
                # Pastikan tipe data standar Python (bukan numpy)
                "estimasi_omzet": round(float(rev), 0),
                "estimasi_pasien": int(round(float(tx)))
            })
            
        return {
            "status": "success",
            "periode_prediksi": weeks,
            "data": results
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error saat kalkulasi prediksi: {str(e)}")

# Menjalankan server jika file ini dieksekusi langsung
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)