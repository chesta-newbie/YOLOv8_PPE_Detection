
import streamlit as st
import cv2
import math
import threading
from pathlib import Path
from ultralytics import YOLO


# ============================================================
# CONFIGURATION
# ============================================================

MODEL_PATH = Path(__file__).parent / "models" / "best2.pt"

KELAS_DIABAIKAN = [
    "abaikan_fall",
    "abaikan_ladder",
    "abaikan_cone"
]

APD_PER_PEKERJA = 5

# Mencegah inferensi model berjalan bersamaan
# pada beberapa thread.
MODEL_LOCK = threading.Lock()


# ============================================================
# LOAD YOLO MODEL
# ============================================================

@st.cache_resource
def load_yolo_model():

    model = YOLO(str(MODEL_PATH))

    return model


# ============================================================
# PPE DETECTION
# ============================================================

def analisis_frame(frame, model):

    with MODEL_LOCK:
        results = model.predict(
            source=frame,
            conf=0.12,
            verbose=False,
            device="cpu"
        )

    total_pekerja = 0
    total_pelanggaran = 0

    list_pelanggaran_frame_ini = []

    # ========================================================
    # PROCESS DETECTION RESULTS
    # ========================================================

    for box in results[0].boxes:

        label_index = int(box.cls[0])
        nama_label = model.names[label_index].lower()

        # Abaikan kelas tertentu
        if nama_label in KELAS_DIABAIKAN:
            continue

        x1, y1, x2, y2 = map(int, box.xyxy[0])

        # Hitung pekerja
        if nama_label == "person":
            total_pekerja += 1

        # Identifikasi pelanggaran
        if "no-" in nama_label:

            total_pelanggaran += 1

            list_pelanggaran_frame_ini.append(
                nama_label.upper()
            )

            warna_kotak = (0, 0, 255)

        else:
            warna_kotak = (0, 255, 0)

        # Gambar bounding box
        cv2.rectangle(
            frame,
            (x1, y1),
            (x2, y2),
            warna_kotak,
            2
        )

        # Gambar label
        cv2.putText(
            frame,
            nama_label.upper(),
            (x1, y1 - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            warna_kotak,
            2
        )

    # ========================================================
    # SAFETY SCORE CALCULATION
    # ========================================================

    if total_pelanggaran > 0 and total_pekerja == 0:
        total_pekerja = 1

    if total_pelanggaran > total_pekerja * APD_PER_PEKERJA:
        total_pekerja = math.ceil(
            total_pelanggaran / APD_PER_PEKERJA
        )

    if total_pekerja > 0:

        max_pelanggaran = total_pekerja * APD_PER_PEKERJA

        safety_score = max(
            0.0,
            (
                (max_pelanggaran - total_pelanggaran)
                / max_pelanggaran
            ) * 100
        )

    else:
        safety_score = 100.0

    # ========================================================
    # RETURN DETECTION RESULTS
    # ========================================================

    return (
        frame,
        safety_score,
        total_pelanggaran,
        list_pelanggaran_frame_ini
    )
