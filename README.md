# 🏥 Clinic AI Forecasting Service

Repository ini berisi **Microservice API** berbasis Python (FastAPI) yang berfungsi untuk memprediksi kinerja klinik gigi di masa depan.

Sistem ini menggunakan algoritma **Machine Learning — Holt-Winters Exponential Smoothing** untuk meramalkan dua metrik utama:

1. **Estimasi Omzet (Revenue)** — dalam Rupiah  
2. **Estimasi Jumlah Pasien (Traffic)** — dalam jumlah orang

---

## 🚀 Fitur Utama

- **FastAPI Framework** – Cepat, ringan, dan otomatis menghasilkan dokumentasi Swagger.
- **Dual Forecasting** – Prediksi finansial dan operasional dipisah untuk akurasi lebih baik.
- **Auto-Loaded Models** – File model `.pkl` dimuat sekali saat startup sehingga respon API < 100ms.
- **Flexible Horizon** – Bisa memprediksi 4 minggu, 8 minggu, atau berapa pun sesuai input parameter.

---

## 📂 Struktur Project

```text
clinic-api-service/
│
├── main.py                        # Kode Utama API Server (FastAPI)
├── model_revenue_forecast.pkl     # Model AI Prediksi Omzet
├── model_transaction_forecast.pkl # Model AI Prediksi Jumlah Pasien
├── requirements.txt               # Daftar library Python
└── README.md                      # Dokumentasi proyek
