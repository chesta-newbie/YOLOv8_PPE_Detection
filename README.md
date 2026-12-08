# Real-Time PPE Detection with YOLOv8 & Image Preprocessing

Sistem deteksi Alat Pelindung Diri (helm, rompi, kacamata, sarung tangan) berbasis YOLOv8 yang dievaluasi dengan beberapa skenario *image preprocessing* untuk meningkatkan ketahanan deteksi pada kondisi pencahayaan bervariasi.

## Perbandingan Eksperimen Preprocessing (Kaggle)
| Skenario Preprocessing | mAP@50 | mAP@50-95 | Precision | Recall |
|---|---|---|---|---|
| Baseline (Raw Image) | 0.xx | 0.xx | 0.xx | 0.xx |
| CLAHE (Contrast Enhancement) | 0.xx | 0.xx | 0.xx | 0.xx |
| Gaussian Blur + Sharpening | 0.xx | 0.xx | 0.xx | 0.xx |

## Cara Menjalankan Secara Lokal
1. `pip install -r requirements.txt`
2. `streamlit run app.py`